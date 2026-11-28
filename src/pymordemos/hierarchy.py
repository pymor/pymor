# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import time
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
from cyclopts import App

from pymor.algorithms.ml.vkoga import GaussianKernel, VKOGARegressor
from pymor.basic import *
from pymor.core.config import config
from pymor.core.exceptions import SklearnMissingError, TorchMissingError
from pymor.models.examples import two_dimensional_parametric_diffusion
from pymor.models.hierarchy import ModelHierarchy
from pymor.reductors.data_driven import AdaptiveDataDrivenReductor

TAGS = ('stationary', 'instationary', 'linear', 'parametric', 'reduced-basis', 'data-driven', 'machine-learning',
        'builtin-discretizer')

app = App(help_on_error=True, help_format='plaintext')


@app.default
def main(
    problem_number: Literal[0, 1],
    regressor: Literal['fcnn', 'vkoga', 'gpr'],
    grid_intervals: int,
    num_parameters: int,
    /, *,
    time_steps: int = 10,
    time_vectorized: bool = True,
    vis: bool = False,
    validation_ratio: float = 0.1,
    input_scaling: bool = False,
    output_scaling: bool = False,
    use_dd_model: bool = True,
    quantity: Literal['state', 'output', 'state+output'] = 'state',
    time_reduction: Literal['max', 'mean'] = 'mean',
):
    """Adaptive model hierarchy combining reduced basis and machine learning methods.

    This demo evaluates an adaptive :class:`~pymor.models.hierarchy.ModelHierarchy` consisting
    of the full-order model, a reduced basis model and, optionally, a data-driven surrogate.
    Problem number 0 is a stationary parametric diffusion problem given by
    :func:`~pymor.models.examples.two_dimensional_parametric_diffusion`, and problem number 1 is
    a parabolic problem with the diffusion coefficient given by
    :func:`~pymor.analyticalproblems.text.text_problem`, discretized using
    :func:`~pymor.discretizers.builtin.cg.discretize_instationary_cg`. The reduced basis model
    is constructed by :class:`~pymor.reductors.coercive.CoerciveRBReductor` or
    :class:`~pymor.reductors.parabolic.ParabolicRBReductor`, respectively. The data-driven
    surrogate is constructed by :class:`~pymor.reductors.data_driven.AdaptiveDataDrivenReductor`
    and approximates the reduced coefficients of the reduced basis model using one of the
    following regressors:

    - a fully connected neural network using PyTorch
      ('fcnn', :class:`~pymor.algorithms.ml.nn.regressor.NeuralNetworkRegressor`),
    - the vectorial kernel orthogonal greedy algorithm
      ('vkoga', :class:`~pymor.algorithms.ml.vkoga.regressor.VKOGARegressor`), or
    - Gaussian process regression using scikit-learn ('gpr').

    The hierarchy starts with empty reduced models. For each randomly sampled parameter, the
    cheapest model is evaluated first, and its a posteriori error estimate for the requested
    quantity is compared to a fixed tolerance. If the estimated error is too large, the
    hierarchy falls back to the next more accurate model and adapts the cheaper models using
    the more accurate solution, i.e., the reduced basis is extended and the data-driven
    surrogate is retrained. The mean speedup compared to the full-order model, the mean
    relative errors and the number of evaluations of each model are printed. Optionally, the
    model usage, the runtimes and the estimated errors are plotted.

    For non-adaptive model order reduction with machine learning methods, see
    :ref:`cyclopts-pymor-demo-data_driven` and :ref:`cyclopts-pymor-demo-data_driven_instationary`.
    See :doc:`/tutorial_mor_with_ml` for background on machine learning methods for model order
    reduction.

    Parameters
    ----------
    problem_number
        Selects the problem to solve [0 or 1].
    regressor
        Regressor to use. Options are neural networks using PyTorch, pyMOR's VKOGA algorithm
        or Gaussian process regression using scikit-learn.
    grid_intervals
        Grid interval count.
    num_parameters
        Number of parameters to evaluate the hierarchy for.
    time_steps
        Number of time steps used for discretization (only used if `problem_number` is 1).
    time_vectorized
        Predict the whole time trajectory at once or iteratively.
    vis
        Visualize estimated errors for the queried parameters.
    validation_ratio
        Ratio of training data used for validation of the neural networks.
    input_scaling
        Scale the input of the regressor (i.e. the parameter).
    output_scaling
        Scale the output of the regressor (i.e. reduced coefficients or output quantity).
    use_dd_model
        Include the data-driven surrogate in the hierarchy. If `False`, the hierarchy
        consists only of the reduced basis model and the full-order model.
    quantity
        Quantity of interest to query and certify: the `'state'` (the solution), the
        `'output'`, or `'state+output'`. The hierarchy selects the model based on the
        error estimator(s) matching the requested quantity; for `'state+output'` a model
        is only accepted if both estimates are below the tolerance.
    time_reduction
        How the time-dependent error estimate of an instationary problem is reduced to a
        single number compared against the tolerance: `'max'` (maximum in time) or
        `'mean'` (mean in time).
    """
    if regressor == 'fcnn' and not config.HAVE_TORCH:
        raise TorchMissingError
    elif (regressor == 'gpr' or input_scaling or output_scaling) and not config.HAVE_SKLEARN:
        raise SklearnMissingError

    assert problem_number in (0, 1), f'Unknown problem number {problem_number}'

    fom, parameter_space = create_fom(problem_number, grid_intervals, time_steps)

    parameters = parameter_space.sample_randomly(num_parameters)

    if regressor == 'fcnn':
        from pymor.algorithms.ml.nn import FullyConnectedNN, NeuralNetworkRegressor
        regressor_type = NeuralNetworkRegressor
        regressor_parameters = {'network': FullyConnectedNN(hidden_layers=[30, 30, 30]),
                                'validation_ratio': validation_ratio}
    elif regressor == 'vkoga':
        kernel = GaussianKernel(length_scale=1.0)
        regressor_type = VKOGARegressor
        regressor_parameters = {'kernel': kernel, 'criterion': 'fp', 'max_centers': 30, 'tol': 1e-6, 'reg': 1e-12}
    elif regressor == 'gpr':
        from sklearn.gaussian_process import GaussianProcessRegressor
        regressor_type = GaussianProcessRegressor
        regressor_parameters = {}

    if input_scaling or output_scaling:
        from sklearn.preprocessing import MinMaxScaler
    if input_scaling:
        input_scaler = MinMaxScaler()
    else:
        input_scaler = None
    if output_scaling:
        output_scaler = MinMaxScaler()
    else:
        output_scaler = None

    if problem_number == 0:
        rb_factory = lambda model: CoerciveRBReductor(model, coercivity_estimator=ProjectionParameterFunctional('mu'))
    else:
        rb_factory = lambda model: ParabolicRBReductor(model, product=model.h1_0_semi_product,
                                                       coercivity_estimator=ProjectionParameterFunctional('diffusion'),
                                                       extension_params={'method': 'pod', 'pod_modes': 1})

    dd_reductor_parameters = {'regressor': lambda: regressor_type(**regressor_parameters),
                              'input_scaler': input_scaler, 'output_scaler': output_scaler,
                              'time_vectorized': (problem_number == 1 and time_vectorized)}

    reductor_factories = [rb_factory]
    model_labels = ['FOM', 'RB']
    if use_dd_model:
        reductor_factories.append(
            lambda model: AdaptiveDataDrivenReductor(dd_reductor_parameters, retrain_interval=1, fom=model))
        model_labels.append('DD')

    time_reduction_fn = {'max': np.max, 'mean': np.mean}[time_reduction]

    tol = 5e-3
    hierarchy = ModelHierarchy(fom, reductor_factories, tol, time_reduction=time_reduction_fn)

    want_state = 'state' in quantity
    want_output = 'output' in quantity

    # quantities requested from the hierarchy and the corresponding a posteriori estimates
    compute_kwargs = {}
    if want_state:
        compute_kwargs.update(solution=True, solution_error_estimate=True)
    if want_output:
        compute_kwargs.update(output=True, output_error_estimate=True)

    print(f'Performing test on parameter set of size {len(parameters)} ...')
    U = fom.solution_space.empty(reserve=len(parameters))
    outputs = []
    timings_fom = []
    for mu in parameters:
        tic = time.perf_counter()
        fom_data = fom.compute(solution=want_state, output=want_output, mu=mu)
        timings_fom.append(time.perf_counter() - tic)
        if want_state:
            U.append(fom_data['solution'])
        if want_output:
            outputs.append(fom_data['output'])

    U_red = fom.solution_space.empty(reserve=len(parameters))
    outputs_red = []
    timings_red = []
    used_models = []
    estimated_errors = []
    for mu in parameters:
        tic = time.perf_counter()
        data = hierarchy.compute(**compute_kwargs, mu=mu)
        timings_red.append(time.perf_counter() - tic)
        if want_state:
            U_red.append(data['solution'])
        if want_output:
            outputs_red.append(data['output'])
        used_models.append(model_labels[data['used_model']])
        error_key = 'solution_error_estimate' if want_state else 'output_error_estimate'
        estimated_errors.append(np.max(data[error_key]))

    timings_fom = np.array(timings_fom)
    timings_red = np.array(timings_red)
    estimated_errors = np.array(estimated_errors)

    print(f'Mean speedup: {np.mean(timings_fom / timings_red)}')
    if want_state:
        norms = U.norm()
        state_errors = (U - U_red).norm() / np.where(norms > 0, norms, 1.)
        print(f'Mean state errors: {np.mean(state_errors)}')
    if want_output:
        ref = np.array([o.ravel() for o in outputs])
        red = np.array([o.ravel() for o in outputs_red])
        norms = np.linalg.norm(ref, axis=1)
        output_errors = np.linalg.norm(ref - red, axis=1) / np.where(norms > 0, norms, 1.)
        print(f'Mean output errors: {np.mean(output_errors)}')

    n = len(used_models)
    for model in ('FOM', 'RB', 'DD'):
        count = used_models.count(model)
        print(f'\t{model}: {count}\t(ratio: {count/n*100:.2f}%)')

    if vis:
        model_colors = {'FOM': 'C0', 'RB': 'C1', 'DD': 'C2'}
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        # Model usage counts
        models = ('FOM', 'RB', 'DD')
        counts = [used_models.count(m) for m in models]
        axes[0].bar(models, counts, color=[model_colors[m] for m in models])
        axes[0].set_ylabel('count')
        axes[0].set_title('Model usage')

        # Runtime box plots
        timing_data = [timings_fom]
        labels = ['FOM (direct)']
        colors = [model_colors['FOM']]
        for model in models:
            idx = [i for i, m in enumerate(used_models) if m == model]
            if idx:
                timing_data.append(timings_red[idx])
                labels.append(f'Hierarchy ({model})')
                colors.append(model_colors[model])
        bplot = axes[1].boxplot(timing_data, patch_artist=True)
        axes[1].set_xticklabels(labels)
        for patch, color in zip(bplot['boxes'], colors, strict=True):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        axes[1].set_yscale('log')
        axes[1].set_ylabel('time [s]')
        axes[1].set_title('Runtimes')

        # Estimated errors
        for model, marker in (('DD', '*'), ('RB', '.')):
            idx = [i for i, m in enumerate(used_models) if m == model]
            if idx:
                axes[2].plot(idx, estimated_errors[idx], marker,
                             color=model_colors[model], label=model)
        axes[2].set_xlabel('parameter index')
        axes[2].set_ylabel('error estimate')
        axes[2].semilogy()
        axes[2].legend()
        axes[2].set_title('Estimated errors')

        fig.tight_layout()
        plt.show()


def create_fom(problem_number, grid_intervals, time_steps):
    print('Discretize ...')
    if problem_number == 0:
        fom = two_dimensional_parametric_diffusion(diameter=1./grid_intervals)
        parameter_space = fom.parameters.space((0.1, 1))
    else:
        stationary_part = text_problem(text='p').with_(outputs=[('l2', ConstantFunction(1., 2))])
        problem = InstationaryProblem(stationary_part, initial_data=ConstantFunction(0., 2), T=1.)
        fom, _ = discretize_instationary_cg(problem, diameter=5., nt=time_steps)
        parameter_space = fom.parameters.space((0.1, 1))

    return fom, parameter_space


if __name__ == '__main__':
    app()
