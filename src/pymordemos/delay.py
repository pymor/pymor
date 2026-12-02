# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import matplotlib.pyplot as plt
from cyclopts import App

from pymor.models.examples import transfer_function_delay_example
from pymor.reductors.h2 import TFIRKAReductor
from pymordemos.heat import fom_properties, run_mor_method

TAGS = ('instationary', 'linear', 'system-theoretic')

app = App(help_on_error=True, help_format='plaintext')

@app.default
def main(
    tau: float = 1,
    a: float = -0.1,
    r: int = 8,
):
    r"""MOR for a system with input delay using only its transfer function.

    This demo reduces the single-input single-output system with input delay

    .. math::
        \begin{aligned}
            \dot{x}(t) &= a x(t) + u(t - \tau), \\
            y(t) &= x(t),
        \end{aligned}

    with transfer function

    .. math::
        H(s) = \frac{e^{-\tau s}}{s - a},

    given by :func:`~pymor.models.examples.transfer_function_delay_example`. For :math:`\tau > 0`,
    this system has no finite-dimensional realization. Therefore, the full-order model is given as
    a :class:`~pymor.models.transfer_function.TransferFunction`, and a
    reduced-order :class:`~pymor.models.iosys.LTIModel` of order :math:`r` is computed with the
    realization-independent iterative rational Krylov algorithm
    (TF-IRKA, :class:`~pymor.reductors.h2.TFIRKAReductor`), which only requires evaluations of the
    transfer function and its derivative.

    The :math:`\mathcal{H}_2`-norm of the full-order model and the
    relative :math:`\mathcal{H}_2`-error of the reduced-order model are printed. The plots show the
    Bode plot of the full-order model, the Bode plots of the full-order and reduced-order models,
    the poles of the reduced-order model, and the magnitude plot of the error system.

    See :doc:`/tutorial_interpolation` for background on interpolatory model order reduction. For a
    parametric system with input delay, see :ref:`cyclopts-pymor-demo-parametric_delay`.

    Parameters
    ----------
    tau
        Time delay.
    a
        Pole without delay.
    r
        Order of the TF-IRKA ROM.
    """
    plt.rcParams['axes.grid'] = True

    # Transfer function
    tf = transfer_function_delay_example(tau=tau, a=a)

    # Bode plot
    w = (1e-4, 1e2)
    fom_properties(tf, w)

    # Transfer function IRKA (TF-IRKA)
    run_mor_method(tf, w, TFIRKAReductor(tf), 'TF-IRKA', r, maxit=1000)


if __name__ == '__main__':
    app()
