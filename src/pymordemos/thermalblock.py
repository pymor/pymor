# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import sys
import time
from pathlib import Path
from typing import Literal

from cyclopts import App

from pymor.algorithms.error import plot_reduction_error_analysis, reduction_error_analysis
from pymor.core.pickle import dump
from pymor.parallel.default import new_parallel_pool

TAGS = ('stationary', 'linear', 'parametric', 'reduced-basis', 'pod', 'builtin-discretizer', 'fenics')

app = App(help_on_error=True, help_format='plaintext')

@app.default
def main(
    xblocks: int, yblocks: int, snapshots: int, rbsize: int,
    /, *,
    adaptive_greedy_gamma: float = 0.2,
    adaptive_greedy_rho: float = 1.1,
    adaptive_greedy_theta: float = 0.,
    alg: Literal['naive', 'greedy', 'adaptive_greedy', 'pod'] = 'greedy',
    cache_region: Literal['none',  'memory', 'disk', 'persistent'] = 'none',
    extension_alg: Literal['trivial', 'gram_schmidt'] = 'gram_schmidt',
    fenics: bool = False,
    greedy_with_error_estimator: bool = True,
    grid: int = 100,
    ipython_engines: int | None = None,
    ipython_profile: str | None = None,
    list_vector_array: bool = False,
    order: int = 1,
    pickle: Path | None = None,
    product: Literal['euclidean', 'h1'] = 'h1',
    plot_err: bool = False,
    plot_error_sequence: bool = False,
    plot_solutions: bool = False,
    reductor: Literal['traditional', 'residual_basis'] = 'residual_basis',
    test: int = 10
):
    """Reduced basis approximation of the thermal block problem.

    This demo constructs reduced order models for the thermal block problem given
    by :func:`~pymor.analyticalproblems.thermalblock.thermal_block_problem`, where the diffusion
    coefficient on each of the XBLOCKS x YBLOCKS blocks is a parameter in :math:`[0.1, 1]`.
    The problem is discretized with linear finite elements using either pyMOR's builtin
    discretizer or FEniCS. The reduced basis is computed using one of the following algorithms:

    - solution snapshots for randomly sampled parameters ('naive'),
    - the weak greedy algorithm on a uniform training set
      ('greedy', :func:`~pymor.algorithms.greedy.rb_greedy`),
    - the weak greedy algorithm with adaptively refined training set
      ('adaptive_greedy', :func:`~pymor.algorithms.adaptivegreedy.rb_adaptive_greedy`), or
    - POD of solution snapshots on a uniform training set
      ('pod', :func:`~pymor.algorithms.pod.pod`).

    The reduced order model is constructed by Galerkin projection
    using :class:`~pymor.reductors.coercive.CoerciveRBReductor`
    or :class:`~pymor.reductors.coercive.SimpleCoerciveRBReductor`, which differ in how the
    residual-based a posteriori error estimator is computed. The greedy algorithms can use
    this error estimator or the true error for selecting parameters. Finally, the reduced
    order model is evaluated on random test parameters
    using :func:`~pymor.algorithms.error.reduction_error_analysis`, and the maximum errors, the
    error estimator effectivities and the condition numbers of the reduced systems are printed.
    Optionally, the computation can be parallelized using IPython, and the reduced model can
    be pickled for later analysis with :ref:`cyclopts-pymor-demo-analyze_pickle`.

    See :doc:`/tutorial_basis_generation` for an introduction to reduced basis generation. For a
    simplified version of this demo, see :ref:`cyclopts-pymor-demo-thermalblock_simple`, and for
    a closer look at the adaptive greedy algorithm,
    see :ref:`cyclopts-pymor-demo-thermalblock_adaptive`.

    Parameters
    ----------
    xblocks
        Number of blocks in x direction.
    yblocks
        Number of blocks in y direction.
    snapshots
        naive: ignored;
        greedy/pod: Number of training_set parameters per block
        (in total SNAPSHOTS^(XBLOCKS * YBLOCKS) parameters);
        adaptive_greedy: size of validation set.
    rbsize
        Size of the reduced basis.
    adaptive_greedy_gamma
        Weight factor for age penalty term in refinement indicators
        (see :func:`~pymor.algorithms.adaptivegreedy.rb_adaptive_greedy`).
    adaptive_greedy_rho
        Maximum allowed ratio between error on validation set and on training set
        (see :func:`~pymor.algorithms.adaptivegreedy.rb_adaptive_greedy`).
    adaptive_greedy_theta
        Ratio of elements to refine
        (see :func:`~pymor.algorithms.adaptivegreedy.rb_adaptive_greedy`).
    alg
        The model reduction algorithm to use.
    cache_region
        Name of cache region to use for caching solution snapshots.
    extension_alg
        Basis extension algorithm to be used.
    fenics
        Use FEniCS model.
    greedy_with_error_estimator
        Use error estimator for basis generation.
    grid
        Use grid with 4*NI*NI elements.
    ipython_engines
        If positive, the number of IPython cluster engines to use for
        parallel greedy search. If zero, no parallelization is performed.
    ipython_profile
        IPython profile to use for parallelization.
    list_vector_array
        Solve using ListVectorArray[NumpyVector] instead of NumpyVectorArray.
    order
        Polynomial order of the Lagrange finite elements to use in FEniCS.
    pickle
        Pickle reduced model, as well as reductor and high-dimensional model
        to files with this prefix.
    product
        Product w.r.t. which to orthonormalize and calculate Riesz representatives.
    plot_err
        Plot error
    plot_error_sequence
        Plot reduction error vs. basis size.
    plot_solutions
        Plot some example solutions.
    reductor
        Reductor (error estimator) to choose.
    test
        Use COUNT snapshots for stochastic error estimation.
    """
    if fenics and cache_region != 'none':
        raise ValueError('Caching of high-dimensional solutions is not supported for FEniCS model.')
    if not fenics and order != 1:
        raise ValueError('Higher-order finite elements only supported for FEniCS model.')

    pool = new_parallel_pool(ipython_num_engines=ipython_engines, ipython_profile=ipython_profile)

    if fenics:
        fom, fom_summary = discretize_fenics(xblocks, yblocks, grid, order)
    else:
        fom, fom_summary = discretize_pymor(xblocks, yblocks, grid, list_vector_array)

    parameter_space = fom.parameters.space(0.1, 1.)

    if cache_region != 'none':
        # building a cache_id is only needed for persistent CacheRegions
        cache_id = (f'pymordemos.thermalblock {fenics} {xblocks} {yblocks}'
                    f'{grid} {order}')
        fom.enable_caching(cache_region, cache_id)

    if plot_solutions:
        print('Showing some solutions')
        Us = ()
        legend = ()
        for mu in parameter_space.sample_randomly(2):
            print(f'Solving for diffusion = \n{mu["diffusion"]} ... ')
            sys.stdout.flush()
            Us = Us + (fom.solve(mu),)
            legend = legend + (str(mu['diffusion']),)
        fom.visualize(Us, legend=legend, title='Detailed Solutions for different parameters',
                      separate_colorbars=False, block=True)

    print('RB generation ...')

    # define estimator for coercivity constant
    from pymor.parameters.functionals import ExpressionParameterFunctional
    coercivity_estimator = ExpressionParameterFunctional('min(diffusion)', fom.parameters)

    # inner product for computation of Riesz representatives
    product = fom.h1_0_semi_product if product == 'h1' else None

    if reductor == 'residual_basis':
        from pymor.reductors.coercive import CoerciveRBReductor
        reductor = CoerciveRBReductor(fom, product=product, coercivity_estimator=coercivity_estimator,
                                      check_orthonormality=False)
    elif reductor == 'traditional':
        from pymor.reductors.coercive import SimpleCoerciveRBReductor
        reductor = SimpleCoerciveRBReductor(fom, product=product, coercivity_estimator=coercivity_estimator,
                                            check_orthonormality=False)
    else:
        assert False  # this should never happen

    if alg == 'naive':
        rom, red_summary = reduce_naive(fom=fom, reductor=reductor, parameter_space=parameter_space,
                                        basis_size=rbsize)
    elif alg == 'greedy':
        parallel = greedy_with_error_estimator or not fenics  # cannot pickle FEniCS model
        rom, red_summary = reduce_greedy(fom=fom, reductor=reductor, parameter_space=parameter_space,
                                         snapshots_per_block=snapshots,
                                         extension_alg_name=extension_alg,
                                         max_extensions=rbsize,
                                         use_error_estimator=greedy_with_error_estimator,
                                         pool=pool if parallel else None)
    elif alg == 'adaptive_greedy':
        parallel = greedy_with_error_estimator or not fenics  # cannot pickle FEniCS model
        rom, red_summary = reduce_adaptive_greedy(fom=fom, reductor=reductor, parameter_space=parameter_space,
                                                  validation_mus=snapshots,
                                                  extension_alg_name=extension_alg,
                                                  max_extensions=rbsize,
                                                  use_error_estimator=greedy_with_error_estimator,
                                                  rho=adaptive_greedy_rho,
                                                  gamma=adaptive_greedy_gamma,
                                                  theta=adaptive_greedy_theta,
                                                  pool=pool if parallel else None)
    elif alg == 'pod':
        rom, red_summary = reduce_pod(fom=fom, reductor=reductor, parameter_space=parameter_space,
                                      snapshots_per_block=snapshots,
                                      basis_size=rbsize)
    else:
        assert False  # this should never happen

    if pickle:
        print(f'\nWriting reduced model to file {pickle}_reduced ...')
        with open(str(pickle) + '_reduced', 'wb') as f:
            dump((rom, parameter_space), f)
        if not fenics:  # FEniCS data structures do not support serialization
            print(f'Writing detailed model and reductor to file {pickle}_detailed ...')
            with open(str(pickle) + '_detailed', 'wb') as f:
                dump((fom, reductor), f)

    print('\nSearching for maximum error on random snapshots ...')

    results = reduction_error_analysis(rom,
                                       fom=fom,
                                       reductor=reductor,
                                       error_estimator=True,
                                       error_norms=(fom.h1_0_semi_norm, fom.l2_norm),
                                       condition=True,
                                       test_mus=parameter_space.sample_randomly(test),
                                       basis_sizes=0 if plot_error_sequence else 1,
                                       pool=None if fenics else pool  # cannot pickle FEniCS model
                                       )

    print('\n*** RESULTS ***\n')
    print(fom_summary)
    print(red_summary)
    print(results['summary'])
    sys.stdout.flush()

    if plot_error_sequence:
        plot_reduction_error_analysis(results)
    if plot_err:
        mumax = results['max_error_mus'][0, -1]
        U = fom.solve(mumax)
        URB = reductor.reconstruct(rom.solve(mumax))
        fom.visualize((U, URB, U - URB), legend=('Detailed Solution', 'Reduced Solution', 'Error'),
                      title='Maximum Error Solution', separate_colorbars=True, block=True)

    global test_results
    test_results = results


def discretize_pymor(xblocks, yblocks, grid_num_intervals, use_list_vector_array):
    from pymor.analyticalproblems.thermalblock import thermal_block_problem
    from pymor.discretizers.builtin import discretize_stationary_cg
    from pymor.discretizers.builtin.list import convert_to_numpy_list_vector_array

    print('Discretize ...')
    # setup analytical problem
    problem = thermal_block_problem(num_blocks=(xblocks, yblocks))

    # discretize using continuous finite elements
    fom, _ = discretize_stationary_cg(problem, diameter=1. / grid_num_intervals)

    if use_list_vector_array:
        fom = convert_to_numpy_list_vector_array(fom)

    summary = f"""pyMOR model:
   number of blocks: {xblocks}x{yblocks}
   grid intervals:   {grid_num_intervals}
   ListVectorArray:  {use_list_vector_array}
"""

    return fom, summary


def discretize_fenics(xblocks, yblocks, grid_num_intervals, element_order):
    from pymor.tools import mpi

    if mpi.parallel:
        from pymor.models.mpi import mpi_wrap_model
        fom = mpi_wrap_model(lambda: _discretize_fenics(xblocks, yblocks, grid_num_intervals, element_order),
                             use_with=True, pickle_local_spaces=False)
    else:
        fom = _discretize_fenics(xblocks, yblocks, grid_num_intervals, element_order)

    summary = f"""FEniCS model:
   number of blocks:      {xblocks}x{yblocks}
   grid intervals:        {grid_num_intervals}
   finite element order:  {element_order}
"""

    return fom, summary


def _discretize_fenics(xblocks, yblocks, grid_num_intervals, element_order):

    from pymor.analyticalproblems.thermalblock import thermal_block_problem
    from pymor.bindings.fenics import FenicsLinearSolver
    from pymor.discretizers.fenics import discretize_stationary_cg

    print('Discretize ...')
    # setup analytical problem
    problem = thermal_block_problem(num_blocks=(xblocks, yblocks))

    # discretize using continuous finite elements
    solver = FenicsLinearSolver(method='cg', preconditioner='jacobi')
    fom, _ = discretize_stationary_cg(problem, diameter=1. / grid_num_intervals, degree=element_order, solver=solver)

    return fom


def reduce_naive(fom, reductor, parameter_space, basis_size):

    tic = time.perf_counter()

    training_set = parameter_space.sample_randomly(basis_size)

    for mu in training_set:
        reductor.extend_basis(fom.solve(mu), method='trivial')

    rom = reductor.reduce()

    elapsed_time = time.perf_counter() - tic

    summary = f"""Naive basis generation:
   basis size set: {basis_size}
   elapsed time:   {elapsed_time}
"""

    return rom, summary


def reduce_greedy(fom, reductor, parameter_space, snapshots_per_block,
                  extension_alg_name, max_extensions, use_error_estimator, pool):

    from pymor.algorithms.greedy import rb_greedy

    # run greedy
    training_set = parameter_space.sample_uniformly(snapshots_per_block)
    greedy_data = rb_greedy(fom, reductor, training_set,
                            use_error_estimator=use_error_estimator, error_norm=fom.h1_0_semi_norm,
                            extension_params={'method': extension_alg_name}, max_extensions=max_extensions,
                            pool=pool)
    rom = greedy_data['rom']

    # generate summary
    real_rb_size = rom.solution_space.dim
    training_set_size = len(training_set)
    summary = f"""Greedy basis generation:
   size of training set:   {training_set_size}
   error estimator used:   {use_error_estimator}
   extension method:       {extension_alg_name}
   prescribed basis size:  {max_extensions}
   actual basis size:      {real_rb_size}
   elapsed time:           {greedy_data['time']}
"""

    return rom, summary


def reduce_adaptive_greedy(fom, reductor, parameter_space, validation_mus,
                           extension_alg_name, max_extensions, use_error_estimator,
                           rho, gamma, theta, pool):

    from pymor.algorithms.adaptivegreedy import rb_adaptive_greedy

    # run greedy
    greedy_data = rb_adaptive_greedy(fom, reductor, parameter_space, validation_mus=-validation_mus,
                                     use_error_estimator=use_error_estimator, error_norm=fom.h1_0_semi_norm,
                                     extension_params={'method': extension_alg_name}, max_extensions=max_extensions,
                                     rho=rho, gamma=gamma, theta=theta, pool=pool)
    rom = greedy_data['rom']

    # generate summary
    real_rb_size = rom.solution_space.dim
    # the validation set consists of `validation_mus` random parameters plus the centers of the
    # adaptive sample set cells
    validation_mus += 1
    summary = f"""Adaptive greedy basis generation:
   initial size of validation set:  {validation_mus}
   error estimator used:            {use_error_estimator}
   extension method:                {extension_alg_name}
   prescribed basis size:           {max_extensions}
   actual basis size:               {real_rb_size}
   elapsed time:                    {greedy_data['time']}
"""

    return rom, summary


def reduce_pod(fom, reductor, parameter_space, snapshots_per_block, basis_size):
    from pymor.algorithms.pod import pod

    tic = time.perf_counter()

    training_set = parameter_space.sample_uniformly(snapshots_per_block)

    print('Solving on training set ...')
    snapshots = fom.operator.source.empty(reserve=len(training_set))
    for mu in training_set:
        snapshots.append(fom.solve(mu))

    print('Performing POD ...')
    basis, singular_values = pod(snapshots, modes=basis_size, product=reductor.products['RB'])

    print('Reducing ...')
    reductor.extend_basis(basis, method='trivial')
    rom = reductor.reduce()

    elapsed_time = time.perf_counter() - tic

    # generate summary
    real_rb_size = rom.solution_space.dim
    training_set_size = len(training_set)
    summary = f"""POD basis generation:
   size of training set:   {training_set_size}
   prescribed basis size:  {basis_size}
   actual basis size:      {real_rb_size}
   elapsed time:           {elapsed_time}
"""

    return rom, summary


if __name__ == '__main__':
    app()
