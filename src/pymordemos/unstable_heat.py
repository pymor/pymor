# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sps
from cyclopts import App

from pymor.algorithms.timestepping import ImplicitEulerTimeStepper
from pymor.core.logger import set_log_levels
from pymor.models.iosys import LTIModel
from pymor.reductors.bt import FDBTReductor
from pymor.reductors.h2 import GapIRKAReductor
from pymordemos.heat import fom_properties, run_mor_method

TAGS = ('instationary', 'linear', 'system-theoretic')

app = App(help_on_error=True, help_format='plaintext')

@app.default
def main(l: float = 50., r: int = 10):
    r"""MOR for an unstable 1D heat equation.

    This demo applies model order reduction methods for unstable systems to a 1D heat equation with
    a reaction term:

    .. math::

        \begin{aligned}
            \partial_t T(\xi, t) &= \partial_{\xi \xi} T(\xi, t) + \lambda T(\xi, t),
            & 0 < \xi < 1,\ t > 0, \\
            -\partial_\xi T(0, t) & = -T(0, t) + u(t),
            & t > 0, \\
            \partial_\xi T(1, t) & = -T(1, t),
            & t > 0, \\
            y(t) & = T(1, t),
            & t > 0,
        \end{aligned}

    where :math:`u(t)` is the input and :math:`y(t)` is the output. A centered finite difference
    discretization yields an :class:`~pymor.models.iosys.LTIModel`, which is unstable for
    sufficiently large :math:`\lambda` (such as the default :math:`\lambda = 50`). Since
    the :math:`\mathcal{H}_2`- and :math:`\mathcal{H}_\infty`-norms are not defined for unstable
    systems, the :math:`\mathcal{L}_2`- and :math:`\mathcal{L}_\infty`- (only if slycot is
    installed) norms are printed, together with the anti-stable poles. The plots show the Bode plot,
    the poles, the singular values based on Bernoulli stabilized Gramians, and the impulse and step
    responses.

    Reduced-order models of order :math:`r` are computed using

    - frequency domain balanced truncation (FDBT, :class:`~pymor.reductors.bt.FDBTReductor`), and
    - Gap-IRKA (:class:`~pymor.reductors.h2.GapIRKAReductor`).

    For each method, the relative :math:`\mathcal{L}_\infty`-error (only if slycot is installed) is
    printed. The plots show the Bode plots of the full-order and reduced-order models, the poles of
    the reduced-order model, the magnitude plot of the error system, and the impulse and step
    responses of both models.

    See :doc:`/tutorial_unstable_lti_systems` for background on model order reduction of unstable
    systems using the same full-order model. For a stable heat equation,
    see :ref:`cyclopts-pymor-demo-heat`.

    Parameters
    ----------
    l
        Parameter for instability.
    r
        Order of the ROMs.
    """
    set_log_levels({
        'pymor.algorithms.gram_schmidt.gram_schmidt': 'WARNING',
        'pymor.solvers.matrix_equations.adi.ADILyapunovSolver': 'WARNING',
        'pymor.reductors.basic.LTIPGReductor': 'WARNING',
    })
    plt.rcParams['axes.grid'] = True

    k = 50
    n = 2 * k + 1

    E = sps.eye(n, format='lil')
    E[0, 0] = E[-1, -1] = 0.5
    E = E.tocsc()

    d0 = n * [-2 * (n - 1)**2 + l]
    d1 = (n - 1) * [(n - 1)**2]
    A = sps.diags([d1, d0, d1], [-1, 0, 1], format='lil')
    A[0, 0] = A[-1, -1] = -n * (n - 1) + l / 2
    A = A.tocsc()

    B = np.zeros((n, 1))
    B[0, 0] = n - 1

    C = np.zeros((1, n))
    C[0, -1] = 1

    # LTI system
    lti = LTIModel.from_matrices(A, B, C, E=E,
                                 T=0.1, time_stepper=ImplicitEulerTimeStepper(100))

    # System properties
    w = (1e-1, 1e3)
    fom_properties(lti, w, stable_lti=False)

    # Model order reduction
    run_mor_method(lti, w, FDBTReductor(lti), 'FDBT', r, stable=False, tol=1e-5)
    run_mor_method(lti, w, GapIRKAReductor(lti), 'GapIRKA', r, stable=False, tol=1e-5)


if __name__ == '__main__':
    app()
