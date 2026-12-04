# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sps
from cyclopts import App

from pymor.core.logger import set_log_levels
from pymor.models.iosys import LTIModel
from pymor.operators.numpy import NumpyMatrixOperator
from pymor.parameters.functionals import ProjectionParameterFunctional
from pymor.reductors.bt import BTReductor
from pymor.reductors.h2 import IRKAReductor
from pymordemos.parametric_heat import fom_properties_param, run_mor_method_param

TAGS = ('instationary', 'linear', 'parametric', 'system-theoretic')

app = App(help_on_error=True, help_format='plaintext')

@app.default
def main(n: int = 100, r: int = 10):
    r"""MOR for a synthetic parametric LTI system.

    This demo reduces the synthetic parametric model from the
    `MOR Wiki <https://modelreduction.org/index.php/Synthetic_parametric_model>`_, which is
    an :class:`~pymor.models.iosys.LTIModel`

    .. math::
        \begin{aligned}
            \dot{x}(t) &= A(\mu) x(t) + B u(t), \\
            y(t) &= C x(t),
        \end{aligned}

    of order :math:`n` with block-diagonal

    .. math::
        A(\mu) = \operatorname{diag}\bigl(A_1(\mu), \ldots, A_{n/2}(\mu)\bigr), \qquad
        A_i(\mu) =
        \begin{bmatrix}
            \mu a_i & b_i \\
            -b_i & \mu a_i
        \end{bmatrix},

    where :math:`a_i \in [-1000, -10]` and :math:`b_i \in [10, 1000]` are
    equidistant, :math:`B = [2, 0, 2, 0, \ldots]^T` and :math:`C = [1, 0, 1, 0, \ldots]`. The poles
    of the system are :math:`\mu a_i \pm \mathrm{i} b_i`, so smaller parameter values lead to less
    damped poles and more pronounced peaks in the frequency response. For each of the parameter
    values :math:`\mu \in \{1/50, 1/20, 1/10, 1/5, 1/2, 1\}`, the system norms are printed, and the
    Bode plot, the poles and the Hankel singular values are plotted.

    For each parameter value, a non-parametric reduced-order model of order :math:`r` is computed
    using balanced truncation (BT, :class:`~pymor.reductors.bt.BTReductor`) and the iterative
    rational Krylov algorithm (IRKA, :class:`~pymor.reductors.h2.IRKAReductor`). For each method and
    parameter value, the relative :math:`\mathcal{H}_2`-, :math:`\mathcal{H}_\infty`- (only if
    slycot is installed) and Hankel-errors are printed. The plots show the Bode plots and poles of
    the reduced-order models, and the magnitude plots of the error systems.

    See :doc:`/tutorial_bt` and :doc:`/tutorial_interpolation` for background on balanced truncation
    and interpolatory methods. For other parametric systems,
    see :ref:`cyclopts-pymor-demo-parametric_heat`.

    Parameters
    ----------
    n
        Order of the FOM.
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
    # set coefficients
    a = -np.linspace(1e1, 1e3, n // 2)
    b = np.linspace(1e1, 1e3, n // 2)
    c = np.ones(n // 2)
    d = np.zeros(n // 2)

    # build 2x2 submatrices
    aa = np.empty(n)
    aa[::2] = a
    aa[1::2] = a
    bb = np.zeros(n)
    bb[::2] = b

    # set up system matrices
    Amu = sps.diags(aa, format='csc')
    A0 = sps.diags([bb, -bb], [1, -1], shape=(n, n), format='csc')
    B = np.zeros((n, 1))
    B[::2, 0] = 2
    C = np.empty((1, n))
    C[0, ::2] = c
    C[0, 1::2] = d

    # form operators
    A0 = NumpyMatrixOperator(A0)
    Amu = NumpyMatrixOperator(Amu)
    B = NumpyMatrixOperator(B)
    C = NumpyMatrixOperator(C)
    A = A0 + Amu * ProjectionParameterFunctional('mu')

    # form a model
    lti = LTIModel(A, B, C)

    mus = [1/50, 1/20, 1/10, 1/5, 1/2, 1]
    w = (10**0.5, 10**3.5)
    fom_properties_param(lti, w, mus)

    # Model order reduction
    run_mor_method_param(lti, r, w, mus, BTReductor, 'BT')
    run_mor_method_param(lti, r, w, mus, IRKAReductor, 'IRKA')


if __name__ == '__main__':
    app()
