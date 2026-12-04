# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Bitangential Hermite interpolation reductors."""

import numpy as np

from pymor.algorithms.gram_schmidt import gram_schmidt, gram_schmidt_biorth
from pymor.algorithms.krylov import rational_arnoldi
from pymor.algorithms.loewner import loewner_quadruple
from pymor.core.base import BasicObject, abstractmethod
from pymor.models.iosys import LinearDelayModel, LTIModel, SecondOrderModel
from pymor.models.transfer_function import TransferFunction
from pymor.parameters.base import Mu
from pymor.reductors.basic import DelayLTIPGReductor, LTIPGReductor, ProjectionBasedReductor, SOLTIPGReductor


class GenericBHIReductor(BasicObject):
    r"""Generic bitangential Hermite interpolation reductor.

    This is a generic reductor for reducing any linear `Model` that has a
    transfer function that is a `FactorizedTransferFunction`
    (see :cite:`BG09`).
    The interpolation here is limited to only up to the first derivative.
    Interpolation points are assumed to be pairwise distinct.

    In particular, given:

    - interpolation points :math:`\sigma_i`,
    - right tangential directions :math:`b_i`, and
    - left tangential directions :math:`c_i`,

    for :math:`i = 1, 2, \ldots, r`,
    which are closed under conjugation
    (if :math:`\sigma_i` is real, then so are :math:`b_i` and :math:`c_i`;
    if :math:`\sigma_i` is complex, there is :math:`\sigma_j` such that
    :math:`\sigma_j = \overline{\sigma_i}`,
    :math:`b_j = \overline{b_i}`,
    :math:`c_j = \overline{c_i}`),
    this reductor finds a transfer function :math:`\hat{H}` such that

    .. math::
        H(\sigma_i) b_i & = \hat{H}(\sigma_i) b_i, \\
        c_i^T H(\sigma_i) & = c_i^T \hat{H}(\sigma_i), \\
        c_i^T H'(\sigma_i) b_i & = c_i^T \hat{H}'(\sigma_i) b_i,

    for all :math:`i = 1, 2, \ldots, r`.

    Parameters
    ----------
    fom
        The full-order |Model| to reduce.
    mu
        |Parameter values|.
    """

    _PGReductor = ProjectionBasedReductor

    def __init__(self, fom, mu=None):
        if not isinstance(mu, Mu):
            mu = fom.parameters.parse(mu)
        assert fom.parameters.assert_compatible(mu)
        self.fom = fom
        self.mu = mu
        self.V = None
        self.W = None
        self._pg_reductor = None
        self._product = None
        self._fom_mu = self._fom_assemble()

    def _B_apply(self, s, V):
        mu = self.mu.with_(s=s)
        return self.fom.transfer_function.B.apply(V, mu=mu)

    def _C_apply_adjoint(self, s, V):
        mu = self.mu.with_(s=s)
        return self.fom.transfer_function.C.apply_adjoint(V, mu=mu)

    def _K_apply_inverse(self, s, V):
        mu = self.mu.with_(s=s)
        return self.fom.transfer_function.K.apply_inverse(V, mu=mu)

    def _K_apply_inverse_adjoint(self, s, V):
        mu = self.mu.with_(s=s)
        return self.fom.transfer_function.K.apply_inverse_adjoint(V, mu=mu)

    @abstractmethod
    def _fom_assemble(self):
        """Return `fom` with its operators assembled for `mu`."""

    def reduce(self, sigma, b, c, projection='orth'):
        """Bitangential Hermite interpolation.

        Parameters
        ----------
        sigma
            Interpolation points (closed under conjugation), sequence of
            length `r`.
        b
            Right tangential directions, |NumPy array| of shape
            `(r, fom.dim_input)`.
        c
            Left tangential directions, |NumPy array| of shape
            `(r, fom.dim_output)`.
        projection
            Projection method:

            - `'orth'`: projection matrices are orthogonalized with
              respect to the Euclidean inner product
            - `'biorth'`: projection matrices are biorthogonalized with
              respect to the E product

        Returns
        -------
        rom
            Reduced-order model.
        """
        r = len(sigma)
        assert b.shape == (r, self.fom.dim_input)
        assert c.shape == (r, self.fom.dim_output)
        assert projection in ('orth', 'biorth')

        b = self.fom.D.source.from_numpy(_normalize_directions(b).T)
        c = self.fom.D.range.from_numpy(_normalize_directions(c).T)

        # compute projection matrices
        self.V = self.fom.solution_space.empty(reserve=r)
        self.W = self.fom.solution_space.empty(reserve=r)
        for i in range(r):
            if sigma[i].imag == 0:
                Bb = self._B_apply(sigma[i].real, b.real[i])
                self.V.append(self._K_apply_inverse(sigma[i].real, Bb))

                CTc = self._C_apply_adjoint(sigma[i].real, c.real[i])
                self.W.append(self._K_apply_inverse_adjoint(sigma[i].real, CTc))
            elif sigma[i].imag > 0:
                Bb = self._B_apply(sigma[i], b[i])
                v = self._K_apply_inverse(sigma[i], Bb)
                self.V.append(v.real)
                self.V.append(v.imag)

                CTc = self._C_apply_adjoint(sigma[i], c[i].conj())
                w = self._K_apply_inverse_adjoint(sigma[i], CTc)
                self.W.append(w.real)
                self.W.append(w.imag)
        if projection == 'orth':
            gram_schmidt(self.V, atol=0, rtol=0, copy=False)
            gram_schmidt(self.W, atol=0, rtol=0, copy=False)
        elif projection == 'biorth':
            gram_schmidt_biorth(self.V, self.W, product=self._product, copy=False)

        # find reduced-order model
        self._pg_reductor = self._PGReductor(self._fom_mu, self.W, self.V,
                                             projection == 'biorth')
        rom = self._pg_reductor.reduce()
        return rom

    def reconstruct(self, u):
        """Reconstruct high-dimensional vector from reduced vector `u`."""
        return self._pg_reductor.reconstruct(u)


class LTIBHIReductor(GenericBHIReductor):
    """Bitangential Hermite interpolation for |LTIModels|.

    Parameters
    ----------
    fom
        The full-order |LTIModel| to reduce.
    mu
        |Parameter values|.
    """

    _PGReductor = LTIPGReductor

    def __init__(self, fom, mu=None):
        assert isinstance(fom, LTIModel)
        super().__init__(fom, mu=mu)
        self._product = self._fom_mu.E

    def _fom_assemble(self):
        return _assemble_fom(self.fom, self.mu, ('A', 'B', 'C', 'D', 'E'))

    def reduce(self, sigma, b, c, projection='orth'):
        """Bitangential Hermite interpolation.

        Parameters
        ----------
        sigma
            Interpolation points (closed under conjugation), sequence of
            length `r`.
        b
            Right tangential directions, |NumPy array| of shape
            `(r, fom.dim_input)`.
        c
            Left tangential directions, |NumPy array| of shape
            `(r, fom.dim_output)`.
        projection
            Projection method:

            - `'orth'`: projection matrices are orthogonalized with
              respect to the Euclidean inner product
            - `'biorth'`: projection matrices are biorthogonalized with
              respect to the E product
            - `'arnoldi'`: projection matrices are orthogonalized using
              the rational Arnoldi process (available only for SISO
              systems).

        Returns
        -------
        rom
            Reduced-order model.
        """
        if projection != 'arnoldi':
            return super().reduce(sigma, b, c, projection=projection)

        assert self.fom.dim_input == 1
        assert self.fom.dim_output == 1
        r = len(sigma)
        assert b.shape == (r, self.fom.dim_input)
        assert c.shape == (r, self.fom.dim_output)

        # compute projection matrices
        fom = self._fom_mu
        self.V = rational_arnoldi(fom.A, fom.E, fom.B, sigma,
                                  shifted_system_solver=fom.shifted_system_solver)
        self.W = rational_arnoldi(fom.A, fom.E, fom.C, sigma, trans=True,
                                  shifted_system_solver=fom.shifted_system_solver)

        # find reduced-order model
        self._pg_reductor = self._PGReductor(fom, self.W, self.V)
        rom = self._pg_reductor.reduce()
        return rom


class SOBHIReductor(GenericBHIReductor):
    """Bitangential Hermite interpolation for |SecondOrderModels|.

    Parameters
    ----------
    fom
        The full-order |SecondOrderModel| to reduce.
    mu
        |Parameter values|.
    """

    _PGReductor = SOLTIPGReductor

    def __init__(self, fom, mu=None):
        assert isinstance(fom, SecondOrderModel)
        super().__init__(fom, mu=mu)
        self._product = self._fom_mu.M

    def _fom_assemble(self):
        return _assemble_fom(self.fom, self.mu, ('M', 'E', 'K', 'B', 'Cp', 'Cv', 'D'))


class DelayBHIReductor(GenericBHIReductor):
    """Bitangential Hermite interpolation for |LinearDelayModels|.

    Parameters
    ----------
    fom
        The full-order |LinearDelayModel| to reduce.
    mu
        |Parameter values|.
    """

    _PGReductor = DelayLTIPGReductor

    def __init__(self, fom, mu=None):
        assert isinstance(fom, LinearDelayModel)
        super().__init__(fom, mu=mu)
        self._product = self._fom_mu.E

    def _fom_assemble(self):
        fom = _assemble_fom(self.fom, self.mu, ('A', 'B', 'C', 'D', 'E'))
        if self.fom.parametric:
            fom = fom.with_(Ad=tuple(op.assemble(mu=self.mu) for op in self.fom.Ad))
        return fom


class TFBHIReductor(BasicObject):
    """Loewner bitangential Hermite interpolation reductor.

    See :cite:`BG12`.

    Parameters
    ----------
    fom
        |TransferFunction| or |Model| with a `transfer_function` attribute.
    mu
        |Parameter values|.
    """

    def __init__(self, fom, mu=None):
        assert isinstance(fom, TransferFunction) or hasattr(fom, 'transfer_function')
        if not isinstance(fom, TransferFunction):
            fom = fom.transfer_function
        if not isinstance(mu, Mu):
            mu = fom.parameters.parse(mu)
        assert fom.parameters.assert_compatible(mu)
        self.fom = fom
        self.mu = mu

    def reduce(self, sigma, b, c):
        """Realization-independent tangential Hermite interpolation.

        Parameters
        ----------
        sigma
            Interpolation points (closed under conjugation), sequence of
            length `r`.
        b
            Right tangential directions, |NumPy array| of shape
            `(r, fom.dim_input)`. Directions at conjugate points must be conjugates.
        c
            Left tangential directions, |NumPy array| of shape
            `(r, fom.dim_output)`. Directions at conjugate points must be conjugates.

        Returns
        -------
        lti
            The reduced-order |LTIModel| interpolating the transfer
            function of `fom`.
        """
        r = len(sigma)
        assert b.shape == (r, self.fom.dim_input)
        assert c.shape == (r, self.fom.dim_output)

        b = _normalize_directions(b)
        c = _normalize_directions(c)

        Hs = np.array([self.fom.eval_tf(s, mu=self.mu) for s in sigma])
        dHs = np.array([self.fom.eval_dtf(s, mu=self.mu) for s in sigma])
        L, Ls, Br, Cr = loewner_quadruple(
            sigma, sigma, Hs, Hs,
            left_directions=c, right_directions=b, derivatives=dHs, force_real=True,
        )
        Er = -L
        Ar = -Ls

        return LTIModel.from_matrices(Ar, Br, Cr, E=Er, sampling_time=self.fom.sampling_time)

    def reconstruct(self, u):
        """Reconstruct high-dimensional vector from reduced vector `u`."""
        raise TypeError(f'The reconstruct method is not available for {self.__class__.__name__}.')


def _assemble_fom(fom, mu, operators):
    """Return `fom` with `operators` assembled for `mu` (or `fom` if it is not parametric)."""
    if not fom.parametric:
        return fom
    return fom.with_(**{op: getattr(fom, op).assemble(mu=mu) for op in operators})


def _normalize_directions(directions):
    """Rescale tangential directions (to avoid overflow or underflow).

    Each direction is scaled to unit norm, which does not change the
    interpolation conditions. For a single input or output, the
    directions are scalars and are replaced by ones.
    """
    r, m = directions.shape
    if m == 1:
        return np.ones((r, 1))
    return directions / np.linalg.norm(directions, axis=1, keepdims=True)
