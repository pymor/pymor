# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import matplotlib.pyplot as plt
import numpy as np
from cyclopts import App

from pymor.algorithms.timestepping import ImplicitEulerTimeStepper
from pymor.core.config import config
from pymor.core.logger import set_log_levels
from pymor.models.examples import heat_equation_1d_example
from pymor.models.iosys import LTIModel, SecondOrderModel
from pymor.models.transfer_function import TransferFunction
from pymor.reductors.bt import BRBTReductor, BTReductor, LQGBTReductor
from pymor.reductors.h2 import IRKAReductor, OneSidedIRKAReductor, TSIAReductor
from pymor.reductors.mt import MTReductor


def fom_properties_param(fom, w, mus):
    """Show properties of the full-order model.

    Parameters
    ----------
    fom
        The full-order `Model` from :mod:`~pymor.models.iosys` or a |TransferFunction|.
    w
        Array of frequencies.
    mus
        List of parameter values.
    """
    # Model info
    print(fom)

    # System norms
    for mu in mus:
        print(f'mu = {mu}:')
        print(f'    H_2-norm of the full model:    {fom.h2_norm(mu=mu):e}')
        if not isinstance(fom, TransferFunction):
            if config.HAVE_SLYCOT:
                print(f'    H_inf-norm of the full model:  {fom.hinf_norm(mu=mu):e}')
            print(f'    Hankel-norm of the full model: {fom.hankel_norm(mu=mu):e}')

    # Figure
    if isinstance(fom, LTIModel) and fom.T is not None:
        fig = plt.figure(figsize=(15, 8), constrained_layout=True)
        fig.suptitle('Full-order model')
        subfigs = fig.subfigures(1, 3)
        subfigs1 = subfigs[1].subfigures(2, 1)
        fig_bode = subfigs[0]
        fig_poles = subfigs1[0]
        fig_sv = subfigs1[1]
        fig_time = subfigs[2]
    elif isinstance(fom, LTIModel | SecondOrderModel):
        fig = plt.figure(figsize=(10, 8), constrained_layout=True)
        fig.suptitle('Full-order model')
        subfigs = fig.subfigures(1, 2)
        subfigs1 = subfigs[1].subfigures(2, 1)
        fig_bode = subfigs[0]
        fig_poles = subfigs1[0]
        fig_sv = subfigs1[1]
        fig_time = None
    else:  # TransferFunction
        fig_bode = plt.figure(figsize=(5, 8), constrained_layout=True)
        fig_poles = None
        fig_sv = None
        fig_time = None
    markers = 'ox+1234'

    # Bode plots
    axs = fig_bode.subplots(2, 1, squeeze=False)
    for mu in mus:
        if isinstance(fom, TransferFunction):
            fom.bode_plot(w, ax=axs, mu=mu, label=fr'$\mu = {mu}$')
        else:
            fom.transfer_function.bode_plot(w, ax=axs, mu=mu, label=fr'$\mu = {mu}$')
    for ax in axs.flat:
        ax.legend()

    # System poles
    if fig_poles is not None:
        ax = fig_poles.subplots()
        for mu, marker in zip(mus, markers, strict=False):
            poles = fom.poles(mu=mu)
            ax.plot(poles.real, poles.imag, marker, fillstyle='none', label=fr'$\mu = {mu}$')
        ax.set_title('System poles')
        ax.set_xlabel('Real')
        ax.set_ylabel('Imag')
        ax.legend()

    # Hankel singular values
    if isinstance(fom, LTIModel):
        ax = fig_sv.subplots()
        for mu, marker in zip(mus, markers, strict=False):
            hsv = fom.hsv(mu=mu)
            ax.semilogy(range(1, len(hsv) + 1), hsv, f'{marker}-', fillstyle='none', label=fr'$\mu = {mu}$')
        ax.set_title('Hankel singular values')
        ax.set_xlabel('Index')
        ax.legend()
    elif isinstance(fom, SecondOrderModel):
        axs = fig_sv.subplots(2, 2, sharex=True, sharey=True)
        for mu in mus:
            psv = fom.psv(mu=mu)
            vsv = fom.vsv(mu=mu)
            pvsv = fom.pvsv(mu=mu)
            vpsv = fom.vpsv(mu=mu)
            axs[0, 0].semilogy(range(1, len(psv) + 1), psv, '.-')
            axs[0, 1].semilogy(range(1, len(vsv) + 1), vsv, '.-', label=fr'$\mu = {mu}$')
            axs[1, 0].semilogy(range(1, len(pvsv) + 1), pvsv, '.-')
            axs[1, 1].semilogy(range(1, len(vpsv) + 1), vpsv, '.-')
        axs[0, 0].set_title('Position s.v.')
        axs[0, 1].set_title('Velocity s.v.')
        axs[1, 0].set_title('Position-velocity s.v.')
        axs[1, 0].set_xlabel('Index')
        axs[1, 1].set_title('Velocity-position s.v.')
        axs[1, 1].set_xlabel('Index')
        axs[0, 1].legend()

    # Time response
    if fig_time is not None:
        fig_i, fig_s = fig_time.subfigures(2, 1)
        fig_i.suptitle('Impulse response')
        fig_s.suptitle('Step response')
        axs_i = fig_i.subplots(fom.dim_output, fom.dim_input, sharex=True, sharey=True, squeeze=False)
        axs_s = fig_s.subplots(fom.dim_output, fom.dim_input, sharex=True, sharey=True, squeeze=False)
        times = np.linspace(0, fom.T, fom.time_stepper.nt + 1)
        for mu, marker in zip(mus, markers, strict=False):
            y_i = fom.impulse_resp(mu=mu)
            y_s = fom.step_resp(mu=mu)
            for i in range(fom.dim_output):
                for j in range(fom.dim_input):
                    axs_i[i, j].plot(times, y_i[i, :, j], f'{marker}-', fillstyle='none', label=fr'$\mu = {mu}$')
                    axs_s[i, j].plot(times, y_s[i, :, j], f'{marker}-', fillstyle='none', label=fr'$\mu = {mu}$')
        for j in range(fom.dim_input):
            axs_i[-1, j].set_xlabel('Time (s)')
            axs_s[-1, j].set_xlabel('Time (s)')
        for ax in axs_i.flat:
            ax.legend()
        for ax in axs_s.flat:
            ax.legend()

    plt.show()


def run_mor_method_param(fom, r, w, mus, reductor_cls, reductor_short_name, **reductor_kwargs):
    """Plot reductor errors for different parameter values.

    Parameters
    ----------
    fom
        The full-order `Model` from :mod:`~pymor.models.iosys` or a |TransferFunction|.
    r
        The order of the reduced-order model.
    w
        Array of frequencies.
    mus
        An array of parameter values.
    reductor_cls
        The reductor class.
    reductor_short_name
        A short name for the reductor.
    reductor_kwargs
        Optional keyword arguments for the reductor class.
    """
    # Reduction
    roms = []
    for mu in mus:
        rom = reductor_cls(fom, mu=mu, **reductor_kwargs).reduce(r)
        roms.append(rom)

    # Errors
    for mu, rom in zip(mus, roms, strict=False):
        err = fom - rom
        print(f'mu = {mu}')
        if not isinstance(fom, TransferFunction):
            error = err.h2_norm(mu=mu)
        else:
            fom_norm = fom.h2_norm(mu=mu)
            rom_norm = rom.h2_norm()
            inner = fom.h2_inner(rom, mu=mu).real
            error = np.sqrt(fom_norm**2 - 2 * inner + rom_norm**2)
        print(f'    {reductor_short_name} relative H_2-error:'
              f'    {error / fom.h2_norm(mu=mu):e}')
        if not isinstance(fom, TransferFunction):
            if config.HAVE_SLYCOT:
                print(f'    {reductor_short_name} relative H_inf-error:'
                      f'  {err.hinf_norm(mu=mu) / fom.hinf_norm(mu=mu):e}')
            print(f'    {reductor_short_name} relative Hankel-error:'
                  f' {err.hankel_norm(mu=mu) / fom.hankel_norm(mu=mu):e}')

    # Figure and subfigures
    if isinstance(fom, LTIModel) and fom.T is not None:
        fig = plt.figure(figsize=(15, 8), constrained_layout=True)
        subfigs = fig.subfigures(1, 3)
        fig_time = subfigs[2]
    else:
        fig = plt.figure(figsize=(10, 8), constrained_layout=True)
        subfigs = fig.subfigures(1, 2)
        fig_time = None
    fig.suptitle(f'{reductor_short_name} reduced-order model')
    subfigs1 = subfigs[1].subfigures(2, 1)
    fig_bode = subfigs[0]
    fig_poles = subfigs1[0]
    fig_mag = subfigs1[1]
    markers = 'ox+1234'

    # Bode plots of reduced-order models
    axs = fig_bode.subplots(2 * fom.dim_output, fom.dim_input, squeeze=False)
    for mu, rom in zip(mus, roms, strict=False):
        rom.transfer_function.bode_plot(w, ax=axs, label=fr'$\mu = {mu}$')
    for ax in axs.flat:
        ax.legend()

    # Poles
    ax = fig_poles.subplots()
    for mu, rom, marker in zip(mus, roms, markers, strict=False):
        poles_rom = rom.poles()
        ax.plot(poles_rom.real, poles_rom.imag, marker, fillstyle='none', label=fr'$\mu = {mu}$')
    ax.set_title("ROM's poles")
    ax.set_xlabel('Real')
    ax.set_ylabel('Imag')
    ax.legend()

    # Magnitude plot of the error systems
    ax = fig_mag.subplots()
    for mu, rom in zip(mus, roms, strict=False):
        if isinstance(fom, TransferFunction):
            (fom - rom).mag_plot(w, ax=ax, mu=mu, label=fr'$\mu = {mu}$')
        else:
            (fom - rom).transfer_function.mag_plot(w, ax=ax, mu=mu, label=fr'$\mu = {mu}$')
    ax.set_title('Magnitude plot of the error system')
    ax.legend()

    # Time response
    if fig_time is not None:
        fig_i, fig_s = fig_time.subfigures(2, 1)
        fig_i.suptitle('Impulse response')
        fig_s.suptitle('Step response')
        axs_i = fig_i.subplots(fom.dim_output, fom.dim_input, sharex=True, sharey=True, squeeze=False)
        axs_s = fig_s.subplots(fom.dim_output, fom.dim_input, sharex=True, sharey=True, squeeze=False)
        times = np.linspace(0, fom.T, fom.time_stepper.nt + 1)
        for mu, rom, marker in zip(mus, roms, markers, strict=False):
            y_i = rom.impulse_resp()
            y_s = rom.step_resp()
            for i in range(fom.dim_output):
                for j in range(fom.dim_input):
                    axs_i[i, j].plot(times, y_i[i, :, j], f'{marker}-', fillstyle='none', label=fr'$\mu = {mu}$')
                    axs_s[i, j].plot(times, y_s[i, :, j], f'{marker}-', fillstyle='none', label=fr'$\mu = {mu}$')
        for j in range(fom.dim_input):
            axs_i[-1, j].set_xlabel('Time (s)')
            axs_s[-1, j].set_xlabel('Time (s)')
        for ax in axs_i.flat:
            ax.legend()
        for ax in axs_s.flat:
            ax.legend()

    plt.show()

TAGS = ('instationary', 'linear', 'parametric', 'system-theoretic', 'builtin-discretizer')

app = App(help_on_error=True, help_format='plaintext')

@app.default
def main(diameter: float = 0.01, r: int = 5):
    r"""MOR for a parametric 1D heat equation with boundary control and observation.

    This demo compares several system-theoretic model order reduction methods for a parametric 1D
    heat equation, given by :func:`~pymor.models.examples.heat_equation_1d_example`:

    .. math::
        \begin{aligned}
            \partial_t z(\xi, t) &= \partial_\xi \bigl(d_\mu(\xi) \partial_\xi z(\xi, t)\bigr),
            & 0 < \xi < 1,\ t > 0, \\
            \partial_\xi z(0, t) &= z(0, t) - u(t), & t > 0, \\
            -\mu \partial_\xi z(1, t) &= z(1, t), & t > 0, \\
            z(\xi, 0) &= 0, & 0 < \xi < 1, \\
            y(t) &= z(1, t), & t > 0,
        \end{aligned}

    where :math:`u(t)` is the input, :math:`y(t)` is the output, and the diffusivity
    is :math:`d_\mu(\xi) = 1` for :math:`\xi \le 1/2` and :math:`d_\mu(\xi) = \mu`
    for :math:`\xi > 1/2`. The problem is discretized with linear finite elements using pyMOR's
    builtin discretizer, and the solutions for the constant input :math:`u(t) = 1` and the parameter
    values :math:`\mu \in \{0.1, 1, 10\}` are visualized. The discretization is then converted into
    a parametric :class:`~pymor.models.iosys.LTIModel`. For each of these parameter values, its
    system norms are printed, and its Bode plot, poles, Hankel singular values, and impulse and step
    responses are plotted.

    For each parameter value, a non-parametric reduced-order model of order :math:`r` is computed
    using

    - balanced truncation (BT, :class:`~pymor.reductors.bt.BTReductor`),
    - linear quadratic Gaussian balanced truncation
      (LQGBT, :class:`~pymor.reductors.bt.LQGBTReductor`),
    - bounded-real balanced truncation (BRBT, :class:`~pymor.reductors.bt.BRBTReductor`),
    - the iterative rational Krylov algorithm (IRKA, :class:`~pymor.reductors.h2.IRKAReductor`),
    - the two-sided iteration algorithm (TSIA, :class:`~pymor.reductors.h2.TSIAReductor`),
    - one-sided IRKA (OS-IRKA, :class:`~pymor.reductors.h2.OneSidedIRKAReductor`), and
    - modal truncation (MT, :class:`~pymor.reductors.mt.MTReductor`).

    For each method and parameter value, the
    relative :math:`\mathcal{H}_2`-, :math:`\mathcal{H}_\infty`- (only if slycot is installed) and
    Hankel-errors are printed. The plots show the Bode plots, the poles, and the impulse and step
    responses of the reduced-order models, as well as the magnitude plots of the error systems.

    See :doc:`/tutorial_lti_systems` for an introduction to LTI systems in pyMOR. For a
    non-parametric 2D heat equation, see :ref:`cyclopts-pymor-demo-heat`, and for a data-driven
    parametric reduced-order model of the same full-order model,
    see :ref:`cyclopts-pymor-demo-dd_parametric_heat`. Other parametric systems are considered
    in :ref:`cyclopts-pymor-demo-parametric_delay`, :ref:`cyclopts-pymor-demo-parametric_string`
    and :ref:`cyclopts-pymor-demo-parametric_synthetic`.

    Parameters
    ----------
    diameter
        Diameter option for the domain discretizer.
    r
        Order of the ROMs.
    """
    set_log_levels({
        'pymor.algorithms.gram_schmidt.gram_schmidt': 'WARNING',
        'pymor.solvers.matrix_equations.adi.ADILyapunovSolver': 'WARNING',
        'pymor.reductors.basic.LTIPGReductor': 'WARNING',
    })
    plt.rcParams['axes.grid'] = True

    # Model
    fom = heat_equation_1d_example(diameter=diameter)

    fom.visualize(fom.solve(mu=0.1))
    fom.visualize(fom.solve(mu=1))
    fom.visualize(fom.solve(mu=10))

    lti = fom.to_lti().with_(T=1, time_stepper=ImplicitEulerTimeStepper(100))

    mus = [0.1, 1, 10]
    w = (1e-1, 1e3)
    fom_properties_param(lti, w, mus)

    # Model order reduction
    run_mor_method_param(lti, r, w, mus, BTReductor, 'BT')
    run_mor_method_param(lti, r, w, mus, LQGBTReductor, 'LQGBT')
    run_mor_method_param(lti, r, w, mus, BRBTReductor, 'BRBT')
    run_mor_method_param(lti, r, w, mus, IRKAReductor, 'IRKA')
    run_mor_method_param(lti, r, w, mus, TSIAReductor, 'TSIA')
    run_mor_method_param(lti, r, w, mus, OneSidedIRKAReductor, 'OS-IRKA', version='V')
    run_mor_method_param(lti, r, w, mus, MTReductor, 'MT')


if __name__ == '__main__':
    app()
