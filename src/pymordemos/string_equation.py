# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sps
from cyclopts import App

from pymor.core.logger import set_log_levels
from pymor.models.iosys import SecondOrderModel
from pymor.reductors.bt import BTReductor
from pymor.reductors.h2 import IRKAReductor
from pymor.reductors.mt import MTReductor
from pymor.reductors.sobt import (
    SOBTfvReductor,
    SOBTpReductor,
    SOBTpvReductor,
    SOBTReductor,
    SOBTvpReductor,
    SOBTvReductor,
)
from pymor.reductors.sor_irka import SORIRKAReductor
from pymordemos.heat import fom_properties, run_mor_method

TAGS = ('instationary', 'linear', 'system-theoretic')

app = App(help_on_error=True, help_format='plaintext')

@app.default
def main(n: int = 101, r: int = 5):
    r"""MOR for a damped string equation as a second-order system.

    This demo compares structure-preserving model order reduction methods for second-order systems
    with methods for first-order systems. The full-order model is
    a :class:`~pymor.models.iosys.SecondOrderModel`

    .. math::
        \begin{aligned}
            M \ddot{x}(t) + E \dot{x}(t) + K x(t) &= B u(t), \\
            y(t) &= C_p x(t),
        \end{aligned}

    of order :math:`n`, which results from a finite difference discretization of a damped string
    with fixed ends. The input :math:`u(t)` is a force acting on the midpoint of the string, and the
    output :math:`y(t)` is the displacement of the midpoint. The system norms are printed, and the
    Bode plot, the poles, and the position, velocity, position-velocity and velocity-position
    singular values are plotted.

    Reduced-order models of order :math:`r` are computed using

    - second-order balanced truncation in its position
      (SOBTp, :class:`~pymor.reductors.sobt.SOBTpReductor`), velocity
      (SOBTv, :class:`~pymor.reductors.sobt.SOBTvReductor`), position-velocity
      (SOBTpv, :class:`~pymor.reductors.sobt.SOBTpvReductor`), velocity-position
      (SOBTvp, :class:`~pymor.reductors.sobt.SOBTvpReductor`), free-velocity
      (SOBTfv, :class:`~pymor.reductors.sobt.SOBTfvReductor`) and standard
      (SOBT, :class:`~pymor.reductors.sobt.SOBTReductor`) variants,
    - second-order reduced IRKA (SOR-IRKA, :class:`~pymor.reductors.sor_irka.SORIRKAReductor`), and
    - balanced truncation (BT, :class:`~pymor.reductors.bt.BTReductor`), the iterative rational
      Krylov algorithm (IRKA, :class:`~pymor.reductors.h2.IRKAReductor`) and modal truncation
      (MT, :class:`~pymor.reductors.mt.MTReductor`) applied to the equivalent
      first-order :class:`~pymor.models.iosys.LTIModel` of order :math:`2n`.

    The second-order methods yield reduced-order models that are again second-order systems, while
    the first-order methods yield first-order reduced-order models. For each method, the
    relative :math:`\mathcal{H}_2`-, :math:`\mathcal{H}_\infty`- (only if slycot is installed) and
    Hankel-errors are printed. The plots show the Bode plots of the full-order and reduced-order
    models, the poles of the reduced-order model, and the magnitude plot of the error system.

    For a parametric version of this demo, where the damping is the parameter,
    see :ref:`cyclopts-pymor-demo-parametric_string`. For first-order systems,
    see :ref:`cyclopts-pymor-demo-heat`.

    Parameters
    ----------
    n
        Order of the full second-order model (odd number).
    r
        Order of the ROMs.
    """
    set_log_levels({
        'pymor.algorithms.gram_schmidt.gram_schmidt': 'WARNING',
        'pymor.solvers.matrix_equations.adi.ADILyapunovSolver': 'WARNING',
        'pymor.reductors.basic.LTIPGReductor': 'WARNING',
        'pymor.reductors.basic.SOLTIPGReductor': 'WARNING',
    })
    plt.rcParams['axes.grid'] = True

    # Assemble matrices
    assert n % 2 == 1, 'The order has to be an odd integer.'

    n2 = (n + 1) // 2

    d = 10  # damping
    k = 0.01  # stiffness

    M = sps.eye(n, format='csc')
    E = d * sps.eye(n, format='csc')
    K = sps.diags([n * [2 * k * n ** 2],
                   (n - 1) * [-k * n ** 2],
                   (n - 1) * [-k * n ** 2]],
                  [0, -1, 1],
                  format='csc')
    B = np.zeros((n, 1))
    B[n2 - 1, 0] = n
    Cp = np.zeros((1, n))
    Cp[0, n2 - 1] = 1

    # Second-order system
    so_sys = SecondOrderModel.from_matrices(M, E, K, B, Cp)

    # System properties
    w = (1e-4, 1e2)
    fom_properties(so_sys, w)

    # Model order reduction
    run_mor_method(so_sys, w, SOBTpReductor(so_sys), 'SOBTp', r)
    run_mor_method(so_sys, w, SOBTvReductor(so_sys), 'SOBTv', r)
    run_mor_method(so_sys, w, SOBTpvReductor(so_sys), 'SOBTpv', r)
    run_mor_method(so_sys, w, SOBTvpReductor(so_sys), 'SOBTvp', r)
    run_mor_method(so_sys, w, SOBTfvReductor(so_sys), 'SOBTfv', r)
    run_mor_method(so_sys, w, SOBTReductor(so_sys), 'SOBT', r)
    run_mor_method(so_sys, w, SORIRKAReductor(so_sys), 'SOR-IRKA', r,
                   irka_options={'maxit': 10})
    run_mor_method(so_sys, w, BTReductor(so_sys.to_lti()), 'BT', r)
    run_mor_method(so_sys, w, IRKAReductor(so_sys.to_lti()), 'IRKA', r)
    run_mor_method(so_sys, w, MTReductor(so_sys.to_lti()), 'MT', r)


if __name__ == '__main__':
    app()
