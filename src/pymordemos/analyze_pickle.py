# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from cyclopts import App
from cyclopts.types import ExistingPath, PositiveInt

from pymor.core.pickle import load

TAGS = ('reduced-basis', 'error-estimation')

app = App(help_on_error=True, help_format='plaintext', help="""
Analysis of pickled reduced order models.

This demo analyzes a pickled reduced order model by evaluating it for random parameters
and comparing its error estimates with the actual reduction errors. The required files are
created by :ref:`cyclopts-pymor-demo-thermalblock` or
:ref:`cyclopts-pymor-demo-thermalblock_adaptive` with the `--pickle` option, which writes the
reduced model and the parameter space to `<prefix>_reduced` and the full-order model and the
reductor to `<prefix>_detailed`. The command `histogram` shows the distribution of the
estimated and actual errors, and the command `convergence` shows how the errors and the
solve times depend on the size of the reduced basis.
"""[1:])

@app.command
def histogram(
    reduced_data: ExistingPath,
    samples: PositiveInt,
    /, *,
    detailed_data: str | None = None,
    error_norm: str | None = None,
):
    """Generate histogram.

    Solves the reduced model and evaluates its error estimator for randomly sampled parameters.
    If `detailed_data` is given, the full-order model is solved as well, and the actual
    reduction errors are computed. The plot shows the estimated errors over the actual errors
    together with histograms of both, or only a histogram of the estimated errors if no
    detailed data is given.

    Parameters
    ----------
    reduced_data
        File containing the pickled reduced model.
    samples
        Number of parameter samples to test with.
    detailed_data
        File containing the high-dimensional model and the reductor.
    error_norm
        Name of the norm in which to compute the errors (e.g. `h1_0_semi`).
        If not given, the Euclidean norm is used.
    """
    print('Loading reduced model ...')
    with open(reduced_data, 'rb') as f:
        rom, parameter_space = load(f)

    mus = parameter_space.sample_randomly(samples)
    us = []
    for mu in mus:
        print(f'Solving reduced for {mu} ... ', end='')
        sys.stdout.flush()
        us.append(rom.solve(mu))
        print('done')

    print()

    if hasattr(rom, 'estimate_error'):
        ests = []
        for mu in mus:
            print(f'Estimating error for {mu} ... ', end='')
            sys.stdout.flush()
            ests.append(rom.estimate_error(mu))
            print('done')

    if detailed_data:
        print('Loading high-dimensional data ...')
        with open(detailed_data, 'rb') as f:
            fom, reductor = load(f)

        errs = []
        for u, mu in zip(us, mus, strict=True):
            print(f'Calculating error for {mu} ... ')
            sys.stdout.flush()
            err = fom.solve(mu) - reductor.reconstruct(u)
            if error_norm:
                errs.append(np.max(getattr(fom, error_norm + '_norm')(err)))
            else:
                errs.append(np.max(err.norm()))
            print('done')

        print()

    try:
        plt.style.use('ggplot')
    except AttributeError:
        pass  # plt.style is only available in newer matplotlib versions

    if hasattr(rom, 'estimate_error') and detailed_data:

        # setup axes
        left, width = 0.1, 0.65
        bottom, height = 0.1, 0.65
        bottom_h = left_h = left+width+0.02
        rect_scatter = [left, bottom, width, height]
        rect_histx = [left, bottom_h, width, 0.2]
        rect_histy = [left_h, bottom, 0.2, height]
        plt.figure(1, figsize=(8, 8))
        axScatter = plt.axes(rect_scatter)
        axHistx = plt.axes(rect_histx)
        axHisty = plt.axes(rect_histy)

        # scatter plot
        total_min = min(np.min(ests), np.min(errs)) * 0.9
        total_max = max(np.max(ests), np.max(errs)) * 1.1
        axScatter.set_xscale('log')
        axScatter.set_yscale('log')
        axScatter.set_xlim([total_min, total_max])
        axScatter.set_ylim([total_min, total_max])
        axScatter.set_xlabel('errors')
        axScatter.set_ylabel('estimates')
        axScatter.plot([total_min, total_max], [total_min, total_max], 'r')
        axScatter.scatter(errs, ests)

        # plot histograms
        x_hist, x_bin_edges = np.histogram(errs, bins=_bins(total_min, total_max))
        axHistx.bar(x_bin_edges[1:], x_hist, width=x_bin_edges[:-1] - x_bin_edges[1:], color='blue')
        y_hist, y_bin_edges = np.histogram(ests, bins=_bins(total_min, total_max))
        axHisty.barh(y_bin_edges[1:], y_hist, height=y_bin_edges[:-1] - y_bin_edges[1:], color='blue')
        axHistx.set_xscale('log')
        axHisty.set_yscale('log')
        axHistx.set_xticklabels([])
        axHisty.set_yticklabels([])
        axHistx.set_xlim(axScatter.get_xlim())
        axHisty.set_ylim(axScatter.get_ylim())
        axHistx.set_ylim([0, max(np.max(x_hist), np.max(y_hist))])
        axHisty.set_xlim([0, max(np.max(x_hist), np.max(y_hist))])

        plt.show()

    elif hasattr(rom, 'estimate_error'):

        total_min = np.min(ests) * 0.9
        total_max = np.max(ests) * 1.1

        hist, bin_edges = np.histogram(ests, bins=_bins(total_min, total_max))
        plt.bar(bin_edges[1:], hist, width=bin_edges[:-1] - bin_edges[1:], color='blue')
        plt.xlim([total_min, total_max])
        plt.xscale('log')
        plt.xlabel('estimated error')

        plt.show()

    elif detailed_data:

        total_min = np.min(ests) * 0.9
        total_max = np.max(ests) * 1.1

        hist, bin_edges = np.histogram(errs, bins=_bins(total_min, total_max))
        plt.bar(bin_edges[1:], hist, width=bin_edges[:-1] - bin_edges[1:], color='blue')
        plt.xlim([total_min, total_max])
        plt.xscale('log')
        plt.xlabel('error')

        plt.show()

    else:
        raise ValueError('Nothing to plot!')


@app.command()
def convergence(
    reduced_data: ExistingPath,
    detailed_data: ExistingPath,
    samples: PositiveInt,
    *,
    error_norm: str | None = None,
    ndim: int | None = None
):
    """Generate convergence plot.

    Reduces the full-order model to reduced bases of different sizes using the pickled reductor
    and solves the reduced models for randomly sampled parameters. The plots show the maximum
    reduction error over the reduced basis size, as well as the average solve time.

    Parameters
    ----------
    reduced_data
        File containing the pickled reduced model.
    detailed_data
        File containing the high-dimensional model and the reductor.
    samples
        Number of parameter samples to test with.
    error_norm
        Name of the norm in which to compute the errors (e.g. `h1_0_semi`).
        If not given, the Euclidean norm is used.
    ndim
        Number of reduced basis dimensions for which to estimate the error.
    """
    print('Loading reduced model ...')
    with open(reduced_data, 'rb') as f:
        rom, parameter_space = load(f)

    print('Loading high-dimensional data ...')
    with open(detailed_data, 'rb') as f:
        fom, reductor = load(f)
    fom.enable_caching('disk')

    dim = rom.solution_space.dim
    if ndim:
        dims = np.linspace(0, dim, ndim, dtype=int)
    else:
        dims = np.arange(dim + 1)

    mus = parameter_space.sample_randomly(samples)

    ESTS = []
    ERRS = []
    T_SOLVES = []
    T_ESTS = []
    for N in dims:
        rom = reductor.reduce(N)
        print(f'N = {N:3} ', end='')
        us = []
        print('solve ', end='')
        sys.stdout.flush()
        start = time.perf_counter()
        for mu in mus:
            us.append(rom.solve(mu))
        T_SOLVES.append((time.perf_counter() - start) * 1000. / len(mus))

        print('estimate ', end='')
        sys.stdout.flush()
        if hasattr(rom, 'estimate'):
            ests = []
            start = time.perf_counter()
            for mu in mus:
                # print('e', end='')
                # sys.stdout.flush()
                ests.append(rom.estimate_error(mu))
            ESTS.append(max(ests))
            T_ESTS.append((time.perf_counter() - start) * 1000. / len(mus))

        print('errors', end='')
        sys.stdout.flush()
        errs = []
        for u, mu in zip(us, mus, strict=True):
            err = fom.solve(mu) - reductor.reconstruct(u)
            if error_norm:
                errs.append(np.max(getattr(fom, error_norm + '_norm')(err)))
            else:
                errs.append(np.max(err.norm()))
        ERRS.append(max(errs))

        print()

    print()

    try:
        plt.style.use('ggplot')
    except AttributeError:
        pass  # plt.style is only available in newer matplotlib versions

    plt.subplot(1, 2, 1)
    if hasattr(rom, 'estimate'):
        plt.semilogy(dims, ESTS, label='max. estimate')
    plt.semilogy(dims, ERRS, label='max. error')
    plt.xlabel('dimension')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(dims, T_SOLVES, label='avg. solve time')
    if hasattr(rom, 'estimate'):
        plt.plot(dims, T_ESTS, label='avg. estimate time')
    plt.xlabel('dimension')
    plt.ylabel('milliseconds')
    plt.legend()

    plt.show()


def _bins(start, stop, steps=100):
    """Compute bins.

    NumPy has a quirk in unreleased master where logspace might sometimes not return a 1d array.
    """
    bins = np.logspace(np.log10(start), np.log10(stop), steps)
    if bins.shape == (steps, 1):
        bins = bins[:, 0]
    return bins


if __name__ == '__main__':
    app()
