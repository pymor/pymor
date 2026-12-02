# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)


import numpy as np
from cyclopts import App

from pymor.basic import *

TAGS = ('stationary', 'linear', 'parametric', 'reduced-basis', 'optimization', 'builtin-discretizer')

app = App(help_on_error=True, help_format='plaintext')

@app.default
def main(
    grid_intervals: int,
    training_samples: int
):
    r"""Example script for solving linear PDE-constrained parameter optimization problems.

    This demo solves a PDE-constrained parameter optimization problem of the form

    .. math::

        \min_{\mu \in [0, \pi]^2} J(\mu),

    where :math:`J(\mu)` is a linear output of the solution of a parametric elliptic problem
    on :math:`[-1, 1]^2`. The diffusion coefficient takes two different parameter-dependent values
    on two small squares and on the rest of the domain. The problem is discretized with linear
    finite elements using :func:`~pymor.discretizers.builtin.cg.discretize_stationary_cg`. The
    optimization problem is solved using the L-BFGS-B method from SciPy, where the gradient
    of :math:`J` is computed using :meth:`~pymor.models.interface.Model.output_d_mu`. First, the
    optimization is performed with the full-order model, which yields the reference solution.
    Then, a reduced basis is computed with the weak greedy algorithm
    (:func:`~pymor.algorithms.greedy.rb_greedy`)
    using :class:`~pymor.reductors.coercive.CoerciveRBReductor`, and the optimization is performed
    with the reduced order model. For both approaches, the computed optimum, the objective
    value, the error with respect to the reference solution, the numbers of iterations and
    function evaluations, and the computation times are printed.

    See :doc:`/tutorial_optimization` for an introduction to PDE-constrained optimization with
    pyMOR. For an adaptive approach using a trust-region method,
    see :ref:`cyclopts-pymor-demo-trust_region`.

    Parameters
    ----------
    grid_intervals
        Grid interval count.
    training_samples
        Number of samples used for training the reduced basis.
    """
    fom, mu_bar = create_fom(grid_intervals)

    parameter_space = fom.parameters.space(0, np.pi)
    ranges = parameter_space.ranges['diffusion']

    initial_guess = fom.parameters.parse([0.25, 0.5])

    def fom_objective_functional(mu):
        return fom.output(mu)[0, 0]

    def fom_gradient_of_functional(mu):
        return fom.output_d_mu(fom.parameters.parse(mu)).to_numpy()

    from functools import partial
    from time import perf_counter

    from scipy.optimize import minimize

    opt_fom_minimization_data = {'num_evals': 0,
                                 'evaluations': [],
                                 'evaluation_points': [],
                                 'time': np.inf}
    tic = perf_counter()
    opt_fom_result = minimize(partial(record_results, fom_objective_functional,
                                      fom.parameters.parse, opt_fom_minimization_data),
                              initial_guess.to_numpy(),
                              method='L-BFGS-B',
                              jac=fom_gradient_of_functional,
                              bounds=(ranges, ranges),
                              options={'ftol': 1e-15})
    opt_fom_minimization_data['time'] = perf_counter()-tic

    reference_mu = opt_fom_result.x

    from pymor.algorithms.greedy import rb_greedy
    from pymor.parameters.functionals import MinThetaParameterFunctional
    from pymor.reductors.coercive import CoerciveRBReductor

    coercivity_estimator = MinThetaParameterFunctional(fom.operator.coefficients, mu_bar)

    training_set = parameter_space.sample_uniformly(training_samples)

    RB_reductor = CoerciveRBReductor(fom, product=fom.energy_product, coercivity_estimator=coercivity_estimator)
    RB_greedy_data = rb_greedy(fom, RB_reductor, training_set, atol=1e-2)
    rom = RB_greedy_data['rom']

    def rom_objective_functional(mu):
        return rom.output(mu)[0, 0]

    def rom_gradient_of_functional(mu):
        return rom.output_d_mu(fom.parameters.parse(mu)).to_numpy()

    opt_rom_minimization_data = {'num_evals': 0,
                                 'evaluations': [],
                                 'evaluation_points': [],
                                 'time': np.inf,
                                 'offline_time': RB_greedy_data['time']}

    tic = perf_counter()
    opt_rom_result = minimize(partial(record_results, rom_objective_functional, fom.parameters.parse,
                                      opt_rom_minimization_data),
                              initial_guess.to_numpy(),
                              method='L-BFGS-B',
                              jac=rom_gradient_of_functional,
                              bounds=(ranges, ranges),
                              options={'ftol': 1e-15})
    opt_rom_minimization_data['time'] = perf_counter()-tic

    print('\nResult of optimization with FOM model and adjoint gradient')
    report(opt_fom_result, fom.parameters.parse, opt_fom_minimization_data, reference_mu)
    print('Result of optimization with ROM model and adjoint gradient')
    report(opt_rom_result, fom.parameters.parse, opt_rom_minimization_data, reference_mu)


def create_fom(grid_intervals, output_type='l2', vector_valued_output=False):
    domain = RectDomain(([-1, -1], [1, 1]))
    indicator_domain = ExpressionFunction(
        '(-2/3. <= x[0] <= -1/3.) * (-2/3. <= x[1] <= -1/3.) * 1. \
       + (-2/3. <= x[0] <= -1/3.) *  (1/3. <= x[1] <=  2/3.) * 1.',
        dim_domain=2)
    rest_of_domain = ConstantFunction(1, 2) - indicator_domain

    f = ExpressionFunction('0.5*pi*pi*cos(0.5*pi*x[0])*cos(0.5*pi*x[1])', dim_domain=2)

    parameters = {'diffusion': 2}
    thetas = [
        ExpressionParameterFunctional(
            '1.1 + sin(diffusion[0])*diffusion[1]',
            parameters,
            derivative_expressions={'diffusion': ['cos(diffusion[0])*diffusion[1]',
                                                  'sin(diffusion[0])']},
        ),
        ExpressionParameterFunctional(
            '1.1 + sin(diffusion[1])',
            parameters,
            derivative_expressions={'diffusion': ['0', 'cos(diffusion[1])']},
        ),
    ]
    diffusion = LincombFunction([rest_of_domain, indicator_domain], thetas)

    theta_J = ExpressionParameterFunctional('1 + 1/5 * diffusion[0] + 1/5 * diffusion[1]', parameters,
                                            derivative_expressions={'diffusion': ['1/5', '1/5']})

    if vector_valued_output:
        problem = StationaryProblem(
            domain, f, diffusion, outputs=[(output_type, f * theta_J), (output_type, f * 0.5 * theta_J)]
        )
    else:
        problem = StationaryProblem(domain, f, diffusion, outputs=[(output_type, f * theta_J)])

    print('Discretize ...')
    mu_bar = problem.parameters.parse([np.pi/2, np.pi/2])
    fom, _ = discretize_stationary_cg(problem, diameter=1. / grid_intervals, mu_energy_product=mu_bar)
    return fom, mu_bar


def record_results(function, parse, data, mu):
    QoI = function(mu)
    data['num_evals'] += 1
    data['evaluation_points'].append(parse(mu).to_numpy())
    data['evaluations'].append(QoI)
    print('.', end='')
    return QoI


def report(result, parse, data, reference_mu):
    if (result.status != 0):
        print('\n failed!')
    else:
        print('\n succeeded!')
        print(f'  mu_min:    {parse(result.x)}')
        print(f'  J(mu_min): {result.fun}')
        print(f'  absolute error w.r.t. reference solution: {np.linalg.norm(result.x-reference_mu):.2e}')
        print(f'  num iterations:        {result.nit}')
        print('  num function calls:    {}'.format(data['num_evals']))
        print('  time:                  {:.5f} seconds'.format(data['time']))
        if 'offline_time' in data:
            print('  offline time:          {:.5f} seconds'.format(data['offline_time']))
    print('')


if __name__ == '__main__':
    app()
