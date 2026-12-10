# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import matplotlib.pyplot as plt
import numpy as np
from cyclopts import App

from pymor.core.logger import set_log_levels
from pymor.models.transfer_function import TransferFunction
from pymor.reductors.h2 import TFIRKAReductor
from pymordemos.parametric_heat import fom_properties_param, run_mor_method_param

TAGS = ('instationary', 'linear', 'parametric', 'system-theoretic')

app = App(help_on_error=True, help_format='plaintext')

@app.default
def main(r: int = 10):
    r"""MOR for a parametric system with input delay using only its transfer function.

    This demo reduces the parametric single-input single-output system with unit input delay

    .. math::
        \begin{aligned}
            \tau \dot{x}(t) &= -x(t) + u(t - 1), \\
            y(t) &= x(t),
        \end{aligned}

    with transfer function

    .. math::
        H(s, \tau) = \frac{e^{-s}}{\tau s + 1},

    where the time constant :math:`\tau` is the parameter. Since this system has no
    finite-dimensional realization, the full-order model is given as a
    parametric :class:`~pymor.models.transfer_function.TransferFunction`. For each of the parameter
    values :math:`\tau \in \{0.01, 0.1, 1\}`, a non-parametric
    reduced-order :class:`~pymor.models.iosys.LTIModel` of order :math:`r` is computed with the
    realization-independent iterative rational Krylov algorithm
    (TF-IRKA, :class:`~pymor.reductors.h2.TFIRKAReductor`), which only requires evaluations of the
    transfer function and its derivative.

    For each parameter value, the :math:`\mathcal{H}_2`-norm of the full-order model and the
    relative :math:`\mathcal{H}_2`-error of the reduced-order model are printed. The plots show the
    Bode plots of the full-order model, the Bode plots and poles of the reduced-order models, and
    the magnitude plots of the error systems.

    For a non-parametric system with input delay, see :ref:`cyclopts-pymor-demo-delay`. For other
    parametric systems, see :ref:`cyclopts-pymor-demo-parametric_heat`.

    Parameters
    ----------
    r
        Order of the TF-IRKA ROM.
    """
    set_log_levels({
        'pymor.algorithms.gram_schmidt.gram_schmidt': 'WARNING',
        'pymor.solvers.matrix_equations.adi.ADILyapunovSolver': 'WARNING',
        'pymor.reductors.basic.LTIPGReductor': 'WARNING',
    })
    plt.rcParams['axes.grid'] = True

    # Model
    def H(s, mu):
        tau = mu['tau'][0]
        return np.array([[np.exp(-s) / (tau * s + 1)]])

    def dH(s, mu):
        tau = mu['tau'][0]
        return np.array([[-(tau * s + tau + 1) * np.exp(-s) / (tau * s + 1) ** 2]])

    fom = TransferFunction(1, 1,
                           H, dH,
                           parameters={'tau': 1})

    mus = [0.01, 0.1, 1]
    w = (1e-2, 1e4)
    fom_properties_param(fom, w, mus)

    # TF-IRKA
    run_mor_method_param(fom, r, w, mus, TFIRKAReductor, 'TF-IRKA')


if __name__ == '__main__':
    app()
