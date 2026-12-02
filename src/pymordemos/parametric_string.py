# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sps
from cyclopts import App

from pymor.core.logger import set_log_levels
from pymor.models.iosys import SecondOrderModel
from pymor.operators.numpy import NumpyMatrixOperator
from pymor.parameters.functionals import ProjectionParameterFunctional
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
from pymordemos.parametric_heat import fom_properties_param, run_mor_method_param

TAGS = ('instationary', 'linear', 'parametric', 'system-theoretic')

app = App(help_on_error=True, help_format='plaintext')

@app.default
def main(n: int = 101, r: int = 5):
    r"""MOR for a parametric damped string equation as a second-order system.

    This demo compares structure-preserving model order reduction methods for second-order systems
    with methods for first-order systems. The full-order model is a
    parametric :class:`~pymor.models.iosys.SecondOrderModel`

    .. math::
        \begin{aligned}
            M \ddot{x}(t) + \mu E \dot{x}(t) + K x(t) &= B u(t), \\
            y(t) &= C_p x(t),
        \end{aligned}

    of order :math:`n`, which results from a finite difference discretization of a damped string
    with fixed ends, where the damping coefficient :math:`\mu` is the parameter. The
    input :math:`u(t)` is a force acting on the midpoint of the string, and the output :math:`y(t)`
    is the displacement of the midpoint. For each of the parameter
    values :math:`\mu \in \{1, 5, 10\}`, the system norms are printed, and the Bode plot, the poles,
    and the position, velocity, position-velocity and velocity-position singular values are plotted.

    For each parameter value, a non-parametric reduced-order model of order :math:`r` is computed
    using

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

    For each method and parameter value, the
    relative :math:`\mathcal{H}_2`-, :math:`\mathcal{H}_\infty`- (only if slycot is installed) and
    Hankel-errors are printed. The plots show the Bode plots and poles of the reduced-order models,
    and the magnitude plots of the error systems.

    For a non-parametric version of this demo, see :ref:`cyclopts-pymor-demo-string_equation`. For
    other parametric systems, see :ref:`cyclopts-pymor-demo-parametric_heat`.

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
    })
    plt.rcParams['axes.grid'] = True

    # Assemble M, D, K, B, C_p
    assert n % 2 == 1, 'The order has to be an odd integer.'

    n2 = (n + 1) // 2

    k = 0.01  # stiffness

    M = sps.eye(n, format='csc')
    E = sps.eye(n, format='csc')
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
    Mop = NumpyMatrixOperator(M)
    Eop = NumpyMatrixOperator(E) * ProjectionParameterFunctional('damping')
    Kop = NumpyMatrixOperator(K)
    Bop = NumpyMatrixOperator(B)
    Cpop = NumpyMatrixOperator(Cp)

    so_sys = SecondOrderModel(Mop, Eop, Kop, Bop, Cpop)

    mus = [1, 5, 10]
    w = (1e-3, 1e2)
    fom_properties_param(so_sys, w, mus)

    # Model order reduction
    run_mor_method_param(so_sys, r, w, mus, SOBTpReductor, 'SOBTp')
    run_mor_method_param(so_sys, r, w, mus, SOBTvReductor, 'SOBTv')
    run_mor_method_param(so_sys, r, w, mus, SOBTpvReductor, 'SOBTpv')
    run_mor_method_param(so_sys, r, w, mus, SOBTvpReductor, 'SOBTvp')
    run_mor_method_param(so_sys, r, w, mus, SOBTfvReductor, 'SOBTfv')
    run_mor_method_param(so_sys, r, w, mus, SOBTReductor, 'SOBT')
    run_mor_method_param(so_sys, r, w, mus, SORIRKAReductor, 'SOR-IRKA')
    run_mor_method_param(so_sys.to_lti(), r, w, mus, BTReductor, 'BT')
    run_mor_method_param(so_sys.to_lti(), r, w, mus, IRKAReductor, 'IRKA')
    run_mor_method_param(so_sys.to_lti(), r, w, mus, MTReductor, 'MT')


if __name__ == '__main__':
    app()
