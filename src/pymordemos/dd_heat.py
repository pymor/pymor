# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import matplotlib.pyplot as plt
import numpy as np
from cyclopts import App

from pymor.core.logger import set_log_levels
from pymor.models.examples import heat_equation_non_parametric_example
from pymor.models.transfer_function import TransferFunction
from pymor.reductors.aaa import PAAAReductor
from pymor.reductors.h2 import VectorFittingReductor
from pymor.reductors.loewner import LoewnerReductor
from pymor.reductors.quadbt import QuadBTReductor


def run_mor_method_dd(fom, ss, reductor_cls, reductor_short_name, reductor_kwargs={}, reduce_args=(), reduce_kwargs={}):
    """Plot data-driven reductor.

    Parameters
    ----------
    fom
        The full-order |LTIModel|.
    ss
        Transfer function sampling values.
    reductor_cls
        The reductor class.
    reductor_short_name
        A short name for the reductor.
    reductor_kwargs
        Optional keyword arguments for the reductor class.
    reduce_args
        Optional positional arguments for the reduce method.
    reduce_kwargs
        Optional keyword arguments for the reduce method.
    """
    samples = reductor_cls.generate_samples(ss * 1j, fom)
    rom = reductor_cls(ss * 1j, samples, **reductor_kwargs).reduce(*reduce_args, **reduce_kwargs)
    err = fom - rom

    n_w = 50
    w = np.geomspace(ss[0]/2, ss[-1]*2, n_w)

    fig, ax = plt.subplots(constrained_layout=True)
    fom.transfer_function.mag_plot(w, ax=ax, label='FOM')
    if isinstance(rom, TransferFunction):
        rom.mag_plot(w, ax=ax, label='ROM', linestyle='dashed')
        err.mag_plot(w, ax=ax, label='Error', linestyle='dotted')
    else:
        rom.transfer_function.mag_plot(w, ax=ax, label='ROM', linestyle='dashed')
        err.transfer_function.mag_plot(w, ax=ax, label='Error', linestyle='dotted')
    ax.set_title(fr'Magnitude plot for {reductor_short_name}')
    ax.legend()


TAGS = ('instationary', 'linear', 'system-theoretic', 'data-driven', 'builtin-discretizer')

app = App(help_on_error=True, help_format='plaintext')

@app.default
def main(
        diameter: float = 0.1,
        n: int = 50,
):
    r"""Data-driven MOR for a 2D heat equation from transfer function samples.

    This demo compares data-driven model order reduction methods, which construct reduced-order
    models only from samples of the transfer function of a full-order model. The full-order model is
    the 2D heat equation from :ref:`cyclopts-pymor-demo-heat`, given
    by :func:`~pymor.models.examples.heat_equation_non_parametric_example` and converted into
    an :class:`~pymor.models.iosys.LTIModel`. Its transfer function :math:`H` is sampled
    at :math:`H(\mathrm{i} \omega_k)` for :math:`n` logarithmically spaced
    frequencies :math:`\omega_k \in [10^{-1}, 10^4]`. The compared methods are

    - the AAA algorithm (AAA, :class:`~pymor.reductors.aaa.PAAAReductor`), which yields a
      rational :class:`~pymor.models.transfer_function.TransferFunction` in barycentric form,
    - the Loewner framework (Loewner, :class:`~pymor.reductors.loewner.LoewnerReductor`), where the
      reduced order is determined by the numerical rank of the Loewner matrices, and
    - vector fitting (VF, :class:`~pymor.reductors.h2.VectorFittingReductor`) with reduced order 20.

    For each method, the plot shows the magnitudes of the transfer functions of the full-order
    model, the reduced-order model, and the error system.

    For a parametric problem, see :ref:`cyclopts-pymor-demo-dd_parametric_heat`, and for system
    identification from impulse response data, see :ref:`cyclopts-pymor-demo-era`.

    Parameters
    ----------
    diameter
        Diameter option for the domain discretizer.
    n
        Number of frequency samples.
    """
    set_log_levels({'pymor.algorithms.gram_schmidt.gram_schmidt': 'WARNING'})

    fom = heat_equation_non_parametric_example(diameter=diameter)
    lti = fom.to_lti()

    ss = np.logspace(-1, 4, n)

    run_mor_method_dd(lti, ss, PAAAReductor, 'AAA')
    run_mor_method_dd(lti, ss, LoewnerReductor, 'Loewner')
    run_mor_method_dd(lti, ss, QuadBTReductor, 'QuadBT', reduce_args=(20,))
    run_mor_method_dd(lti, ss, VectorFittingReductor, 'VF', reduce_args=(20,), reduce_kwargs={'maxit': 30})

    plt.show()


if __name__ == '__main__':
    app()
