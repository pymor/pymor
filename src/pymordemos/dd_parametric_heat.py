# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import matplotlib.colors as cm
import matplotlib.pyplot as plt
import numpy as np
import scipy.linalg as spla
from cyclopts import App

from pymor.core.logger import set_log_levels
from pymor.models.examples import heat_equation_1d_example
from pymor.reductors.aaa import PAAAReductor


def run_mor_method_dd_param(fom, ss, pp, reductor_cls, reductor_short_name, **reductor_kwargs):
    """Plot reductor for a sample parameter.

    Parameters
    ----------
    fom
        The full-order |LTIModel|.
    ss
        Transfer function sampling values.
    pp
        Parameter sampling values.
    reductor_cls
        The reductor class.
    reductor_short_name
        A short name for the reductor.
    reductor_kwargs
        Optional keyword arguments for the reductor class.
    """
    # Reduction
    sampling_values = [ss * 1j, pp]
    samples = reductor_cls.generate_samples(sampling_values, fom)
    reductor_kwargs.setdefault('parameters', fom.parameters)
    rom = reductor_cls(sampling_values, samples, **reductor_kwargs).reduce()
    err = fom - rom

    n_w = 50
    n_p = 50
    w = np.geomspace(ss[0]/2, ss[-1]*2, n_w)
    p = np.geomspace(pp[0]/2, pp[-1]*2, n_p)

    fig, axs = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    ax = axs[0]
    sample_mu = np.median(pp)
    fom.transfer_function.mag_plot(w, ax=ax, mu=sample_mu, label='FOM')
    rom.mag_plot(w, ax=ax, mu=sample_mu, label='ROM', linestyle='dashed')
    err.mag_plot(w, ax=ax, mu=sample_mu, label='Error', linestyle='dotted')
    ax.set_title(fr'Magnitude plot for {reductor_short_name} with $\mu = {sample_mu}$')
    ax.legend()

    ax = axs[1]
    C = np.zeros((n_p, n_w))
    for i, mu in enumerate(p):
        C[i] = spla.norm(err.freq_resp(w, mu=mu), axis=(1, 2))
    out = ax.pcolormesh(w, p, C, shading='gouraud', norm=cm.LogNorm())
    ax.plot(*np.meshgrid(ss, pp, indexing='ij'), 'r.')
    ax.set(
        title=f'Magnitude plot for {reductor_short_name} error system',
        xlabel='Frequency (rad/s)',
        ylabel='Parameter',
        xscale='log',
        yscale='log',
    )
    fig.colorbar(out)

    plt.show()


TAGS = ('instationary', 'linear', 'parametric', 'system-theoretic', 'data-driven', 'builtin-discretizer')

app = App(help_on_error=True, help_format='plaintext')

@app.default
def main(
    diameter: float = 0.01,
    n: int = 50,
    m: int = 10
):
    r"""Data-driven MOR for a parametric 1D heat equation using p-AAA.

    This demo constructs a parametric reduced-order model only from samples of the transfer
    function :math:`H(s, \mu)` of a parametric full-order model, using the parametric AAA algorithm
    (p-AAA, :class:`~pymor.reductors.aaa.PAAAReductor`). The full-order model is the parametric 1D
    heat equation from :ref:`cyclopts-pymor-demo-parametric_heat`, given
    by :func:`~pymor.models.examples.heat_equation_1d_example` and converted into
    an :class:`~pymor.models.iosys.LTIModel`, where the parameter :math:`\mu` is the diffusivity in
    the right half of the domain. The transfer function is sampled
    at :math:`H(\mathrm{i} \omega_k, \mu_l)` for :math:`n` logarithmically spaced
    frequencies :math:`\omega_k \in [10^{-1}, 10^4]` and :math:`m` equidistant parameter
    values :math:`\mu_l \in [10, 100]`. The result is a
    rational :class:`~pymor.models.transfer_function.TransferFunction` in barycentric form.

    The plots show the magnitudes of the transfer functions of the full-order model, the
    reduced-order model, and the error system for the median sampled parameter value, as well as the
    magnitude of the error system over frequency and parameter, including frequencies and parameter
    values outside of the sampled ranges. The sampling points are marked in red.

    For non-parametric data-driven methods, see :ref:`cyclopts-pymor-demo-dd_heat`.

    Parameters
    ----------
    diameter
        Diameter option for the domain discretizer.
    n
        Number of frequency samples.
    m
        Number of parameter samples.
    """
    set_log_levels({'pymor.algorithms.gram_schmidt.gram_schmidt': 'WARNING'})

    # Model
    fom = heat_equation_1d_example(diameter=diameter)

    lti = fom.to_lti()

    ss = np.logspace(-1, 4, n)
    pp = np.linspace(10, 100, m)

    run_mor_method_dd_param(lti, ss, pp, PAAAReductor, 'p-AAA')


if __name__ == '__main__':
    app()
