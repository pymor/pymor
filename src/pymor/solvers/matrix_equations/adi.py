# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""ADI iteration for Lyapunov equations."""

import numpy as np
import scipy.linalg as spla

from pymor.algorithms.eigs import _arnoldi
from pymor.algorithms.gram_schmidt import gram_schmidt
from pymor.core.defaults import defaults
from pymor.operators.constructions import IdentityOperator, InverseOperator
from pymor.solvers.matrix_equations.interface import LyapunovSolverLR
from pymor.tools.random import new_rng
from pymor.vectorarrays.constructions import cat_arrays


class ADILyapunovSolver(LyapunovSolverLR):
    r"""Compute a low-rank factor of the solution of a |LyapunovEquation| using ADI iteration.

    Uses the low-rank ADI iteration as described in Algorithm 4.3 in :cite:`PK16`.

    Parameters
    ----------
    adi_tol
        Convergence tolerance for the ADI iteration.
    adi_maxiter
        Maximum number of ADI steps. A real shift counts as one step, a
        complex-conjugate shift pair as two.
    adi_shifts
        Strategy for computing the ADI shift parameters, either
        ``'projection_shifts'`` or ``'wachspress_shifts'``.
    shifted_system_solver
        The |Solver| for the shifted systems.
    projection_shifts_init_maxiter
        Maximum number of attempts to generate stable initial shifts
        before an error is raised. See :func:`projection_shifts_init`.
    projection_shifts_subspace_columns
        Number of trailing iterate blocks of the current low-rank factor
        used to span the Galerkin subspace for the subsequent shifts.
        See :func:`projection_shifts`.
    wachspress_large_ritz_num
        Number of Arnoldi iterations for approximating the largest-modulus
        eigenvalues of :math:`E^{-1} A`. See :func:`wachspress_shifts_init`.
    wachspress_small_ritz_num
        Number of Arnoldi iterations (applied to :math:`A^{-1} E`) for approximating
        the smallest-modulus eigenvalues of :math:`E^{-1} A`.
        See :func:`wachspress_shifts_init`.
    wachspress_tol
        Tolerance determining how many Wachspress shifts are generated.
        See :func:`wachspress_shifts_init`.

    """

    @defaults('adi_tol', 'adi_maxiter', 'adi_shifts', 'shifted_system_solver',
          'projection_shifts_init_maxiter', 'projection_shifts_subspace_columns',
          'wachspress_large_ritz_num', 'wachspress_small_ritz_num', 'wachspress_tol')
    def __init__(self, adi_tol=1e-10, adi_maxiter=500, adi_shifts='projection_shifts',
                 shifted_system_solver=None, projection_shifts_init_maxiter=20, projection_shifts_subspace_columns=6,
                 wachspress_large_ritz_num=50, wachspress_small_ritz_num=25, wachspress_tol=1e-10):

        super().__init__()
        self.adi_tol = adi_tol
        self.adi_maxiter = adi_maxiter
        self.adi_shifts = adi_shifts
        self.shifted_system_solver = shifted_system_solver
        self.projection_shifts_init_maxiter = projection_shifts_init_maxiter
        self.projection_shifts_subspace_columns = projection_shifts_subspace_columns
        self.wachspress_large_ritz_num = wachspress_large_ritz_num
        self.wachspress_small_ritz_num = wachspress_small_ritz_num
        self.wachspress_tol = wachspress_tol

    def _solve(self, equation):
        A, E, B, = equation.A , equation.E, equation.B
        trans = equation.trans
        cont_time = equation.cont_time

        if not cont_time:
            raise NotImplementedError

        if self.adi_shifts == 'projection_shifts':
            init_shifts = self.projection_shifts_init
            iteration_shifts = self.projection_shifts
        elif self.adi_shifts == 'wachspress_shifts':
            init_shifts = self.wachspress_shifts_init
            iteration_shifts = self.cycle_shifts
        else:
            raise ValueError('Unknown low-rank ADI shift strategy.')

        solver = self.shifted_system_solver

        if E is None:
            E = IdentityOperator(A.source)

        Z = A.source.empty()
        W = B.copy()

        j = 0
        j_shift = 0
        shifts = init_shifts(A, E, W)
        res = np.linalg.norm(W.gramian(), ord=2)
        init_res = res
        Btol = res * self.adi_tol

        while res > Btol and j < self.adi_maxiter:
            if shifts[j_shift].imag == 0:
                AaE = A + shifts[j_shift].real * E
                if not trans:
                    V = AaE.apply_inverse(W, solver=solver)
                    W -= E.apply(V) * (2 * shifts[j_shift].real)
                else:
                    V = AaE.apply_inverse_adjoint(W, solver=solver)
                    W -= E.apply_adjoint(V) * (2 * shifts[j_shift].real)
                Z.append(V * np.sqrt(-2 * shifts[j_shift].real))
                j += 1
            else:
                AaE = A + shifts[j_shift] * E
                gs = -4 * shifts[j_shift].real
                d = shifts[j_shift].real / shifts[j_shift].imag
                if not trans:
                    V = AaE.apply_inverse(W, solver=solver)
                    W += E.apply(V.real + V.imag * d) * gs
                else:
                    V = AaE.apply_inverse_adjoint(W, solver=solver).conj()
                    W += E.apply_adjoint(V.real + V.imag * d) * gs
                g = np.sqrt(gs)
                Z.append((V.real + V.imag * d) * g)
                Z.append(V.imag * (g * np.sqrt(d**2 + 1)))
                j += 2
            j_shift += 1
            res = np.linalg.norm(W.gramian(), ord=2)
            self.logger.info(f'Relative residual at step {j}: {res/init_res:.5e}')
            if j_shift >= shifts.size:
                shifts = iteration_shifts(A, E, V, Z, shifts)
                j_shift = 0

        if res > Btol:
            self.logger.warning(f'Prescribed relative residual tolerance was not achieved '
                            f'({res/init_res:e} > {self.adi_tol:e}) after {self.adi_maxiter} ADI steps.')

        return Z


    def projection_shifts_init(self, A, E, B):
        """Find starting projection shifts.

        Uses Galerkin projection on the space spanned by the right-hand side if
        it produces stable shifts.
        Otherwise, uses a randomly generated subspace.
        See :cite:`PK16`, pp. 92-95.

        Parameters
        ----------
        A
            The |Operator| A from the corresponding Lyapunov equation.
        E
            The |Operator| E from the corresponding Lyapunov equation.
        B
            The |VectorArray| B from the corresponding Lyapunov equation.

        Returns
        -------
        shifts
            A |NumPy array| containing a set of stable shift parameters.
        """
        rng = new_rng(0)
        for i in range(self.projection_shifts_init_maxiter):
            Q = gram_schmidt(B, atol=0, rtol=0)
            shifts = spla.eigvals(A.apply2(Q, Q), E.apply2(Q, Q))
            shifts = shifts[shifts.real < 0]
            if shifts.size == 0:
                # use random subspace instead of span{B} (with same dimensions)
                with rng:
                    B = B.random(len(B), distribution='normal')
            else:
                return shifts
        raise RuntimeError('Could not generate initial shifts for low-rank ADI iteration.')


    def projection_shifts(self, A, E, V, Z, prev_shifts):
        """Find further projection shifts.

        Uses Galerkin projection on spaces spanned by ADI iterates.
        See :cite:`PK16`, pp. 92-95.

        Parameters
        ----------
        A
            The |Operator| A from the corresponding Lyapunov equation.
        E
            The |Operator| E from the corresponding Lyapunov equation.
        V
            A |VectorArray| representing the currently computed iterate.
        Z
            A |VectorArray| representing the current approximate solution.
        prev_shifts
            A |NumPy array| containing the set of all previously used shift
            parameters.

        Returns
        -------
        shifts
            A |NumPy array| containing a set of stable shift parameters.
        """
        if self.projection_shifts_subspace_columns == 1:
            if prev_shifts[-1].imag != 0:
                Q = gram_schmidt(cat_arrays([V.real, V.imag]), atol=0, rtol=0)
            else:
                Q = gram_schmidt(V, atol=0, rtol=0)
        else:
            num_columns = self.projection_shifts_subspace_columns * len(V)
            Q = gram_schmidt(Z[-num_columns:], atol=0, rtol=0)

        shifts = spla.eigvals(A.apply2(Q, Q), E.apply2(Q, Q))
        shifts = shifts[shifts.real < 0]
        shifts = shifts[shifts.imag >= 0]
        if shifts.size == 0:
            return prev_shifts
        else:
            shifts.imag[-shifts.imag / shifts.real < 1e-12] = 0
            shifts = shifts[np.abs(shifts).argsort()]
            return shifts


    def wachspress_shifts_init(self, A, E, B):
        """Compute optimal shifts for symmetric matrices.

        This method computes optimal shift parameters for the ADI iteration
        based on Wachspress' method which is discussed in :cite:`LiW02`. This
        implementation assumes that :math:`A` and :math:`E` are both real and
        symmetric.

        Parameters
        ----------
        A
            The |Operator| A from the corresponding Lyapunov equation.
        E
            The |Operator| E from the corresponding Lyapunov equation.
        B
            The |VectorArray| B from the corresponding Lyapunov equation.

        Returns
        -------
        shifts
            A |NumPy array| containing a set of stable shift parameters.
        """
        b = B[0]  # this will work with an arbitrary vector
        _, Hl, _ = _arnoldi(InverseOperator(E) @ A, self.wachspress_large_ritz_num, b, False)
        _, Hs, _ = _arnoldi(InverseOperator(A) @ E, self.wachspress_small_ritz_num, b, False)

        rvs = np.concatenate((spla.eigvals(Hl), 1 / spla.eigvals(Hs)))

        a = min(np.abs(np.real(rvs)))
        b = max(np.abs(np.real(rvs)))

        alpha = np.arctan(max(np.imag(rvs)/np.real(rvs)))

        if alpha == 0:
            kp = a / b
        else:
            cos2b = 2 / (1 + 0.5 * (a/b + b/a))
            m = 2 * np.cos(alpha)**2 / cos2b - 1
            if m < 1:
                # shifts are complex, method not applicable
                raise NotImplementedError('ADI shift parameter strategy can not handle complex shifts.')
            kp = 1 / (m + np.sqrt(m**2 - 1))

        # make sure k is not exactly 1
        k = min(1 - np.spacing(1), np.sqrt(1 - kp**2))

        # computes elliptic integral
        def ell_int(k, phi):
            g = 0.
            a0 = 1.
            b0 = min(1 - np.spacing(1), np.sqrt(1 - k**2))
            d0 = phi
            r = k**2
            fac = 1.
            for _ in range(40):
                a = (a0+b0) / 2
                b = np.sqrt(a0 * b0)
                c = (a0-b0) / 2
                fac = 2 * fac
                r = r + fac * c * c
                if phi != np.pi / 2:
                    d = d0 + np.arctan((b0/a0) * np.tan(d0))
                    g = g + c * np.sin(d)
                    d0 = d + np.pi * np.fix(d / np.pi + 0.5)
                a0 = a
                b0 = b
                if (c < 1.0e-15):
                    break
            ck = np.pi / (2.0 * a)
            if phi == np.pi / 2:
                F = ck
            else:
                F = d0 / (fac * a)
            return F

        # evaluates elliptic function
        def ell_val(u, k):
            a = np.array([1])
            b = np.array([min(1 - np.spacing(1), np.sqrt(1 - k**2))])
            c = np.array([k])
            i = 0
            while np.abs(c[i] > np.spacing(1)):
                a = np.append(a, (a[i] + b[i]) / 2)
                b = np.append(b, np.sqrt(a[i] * b[i]))
                c = np.append(c, (a[i] - b[i]) / 2)
                i = i + 1

            p1 = 2**i * a[i] * u
            p0 = 0

            for j in range(i, 0, -1):
                if j < i:
                    p1 = p0
                p0 = (p1 + np.arcsin(c[j] * np.sin(np.fmod(p1, 2*np.pi)) / a[j])) / 2
            arg = 1 - k**2 * np.sin(np.fmod(p0, np.pi))**2
            if arg < 1:
                return np.sqrt(arg)
            else:
                return np.cos(np.fmod(p0, 2 * np.pi)) / np.cos(p1 - p0)

        K = ell_int(k, np.pi / 2)
        if alpha == 0:
            v = ell_int(kp, np.pi / 2)
        else:
            v = ell_int(kp, np.arcsin(np.sqrt(a / (b * kp))))

        J = int(np.ceil(K / (2*v*np.pi) * np.log(4/self.wachspress_tol)))
        p = np.empty(J)
        for i in range(J):
            p[i] = -np.sqrt(a*b/kp)*ell_val((i+0.5)*K/J, k)

        return p


    def cycle_shifts(self, A, E, V, Z, prev_shifts):
        """Return previously computed shifts."""
        return prev_shifts
