# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Randomized linear algebra algorithms."""

import numpy as np
import scipy.linalg as spla
from scipy.special import erfinv

from pymor.algorithms.chol_qr import shifted_chol_qr
from pymor.algorithms.eigs import eigs
from pymor.algorithms.gram_schmidt import gram_schmidt
from pymor.algorithms.svd_va import SVD_VA_METHODS
from pymor.core.base import BasicObject
from pymor.core.defaults import defaults
from pymor.core.logger import getLogger
from pymor.operators.constructions import AdjointOperator, IdentityOperator, InverseOperator
from pymor.operators.interface import Operator


class RandomizedRangeFinder(BasicObject):
    r"""Adaptive randomized range approximation of `A`.

    Algorithm 1 in :cite:`BS18` is used as the default error estimator.

    Given the |Operator| `A`, the return value of this method is the |VectorArray|
    `B` with the property

    .. math::
        \Vert A - P_{\operatorname{span}(B)} A \Vert \leq \mathtt{tol}

    with a failure probability smaller than `failure_tolerance`, where the norm denotes the operator
    norm. The inner product of the range of `A` is given by `range_product` and the inner product of
    the source of `A` is given by `source_product`.

    A faster alternative is the leave-one-out error estimator from :cite:`ET24` which can be
    activated by setting `error_estimator='loo'`. The leave-one-out error estimator estimates the
    Frobenius norm of the approximation error. Note that while it can be faster and more accurate in
    practice, this option only supports Euclidean inner products and there are no results on its
    failure probability so far.

    Parameters
    ----------
    A
        The |Operator| A.
    source_product
        Inner product |Operator| of the source of A.
    range_product
        Inner product |Operator| of the range of A.
    power_iterations
        Number of power iterations.
    A_adj
        Adjoint |Operator| to use for power iterations. If `None` the
        adjoint is computed using `A`, `source_product` and `range_product`.
        Set to `A` for a known self-adjoint operator.
    failure_tolerance
        Maximum failure probability. Only needed for error_estimator='bs18'.
    num_testvecs
        Number of test vectors. Only needed for error_estimator='bs18'.
    lambda_min
        The smallest eigenvalue of source_product. Only needed for error_estimator='bs18'.
        If `None`, the smallest eigenvalue is computed using scipy.
    block_size
        Number of basis vectors to add per iteration.
    iscomplex
        If `True`, the random vectors are chosen complex.
    qr_method
        QR method used for orthogonalization. Either 'gram_schmidt' (default) or 'shifted_chol_qr'.
    error_estimator
        The error estimator used. Either 'bs18' (default) or 'loo'.
    """

    @defaults('num_testvecs', 'failure_tolerance', 'qr_method', 'error_estimator')
    def __init__(self, A, range_product=None, source_product=None, A_adj=None, power_iterations=0, block_size=None,
                 failure_tolerance=1e-15, num_testvecs=20, lambda_min=None, iscomplex=False, qr_method='gram_schmidt',
                 error_estimator='bs18', qr_opts={}):
        assert isinstance(A, Operator)
        assert range_product is None or isinstance(range_product, Operator)
        assert source_product is None or isinstance(source_product, Operator)
        assert lambda_min is None or lambda_min > 0
        assert qr_method in ('gram_schmidt', 'shifted_chol_qr')
        assert error_estimator in ('bs18', 'loo')
        if error_estimator == 'loo':
            assert range_product is None
            assert source_product is None

        if A_adj is None:
            A_adj = AdjointOperator(A, range_product=range_product, source_product=source_product)

        self.A = A
        self.range_product = range_product
        self.source_product = source_product
        self.A_adj = A_adj
        self.power_iterations = power_iterations
        self.block_size = block_size
        self.failure_tolerance = failure_tolerance
        self.num_testvecs = num_testvecs
        self.lambda_min = lambda_min
        self.iscomplex = iscomplex
        self.qr_method = qr_method
        self.error_estimator = error_estimator
        self.qr_opts = qr_opts

        self.estimate_error = self._bs18_estimator if error_estimator == 'bs18' else self._loo_estimator
        self.Omega = A.range.empty()  # the test vectors for 'bs18' or the drawn samples for 'loo'.
        self.estimator_last_basis_size, self.last_estimated_error = 0, np.inf
        self.Q = [A.range.empty() for _ in range(power_iterations+1)]
        self.R = [np.empty((0,0)) for _ in range(power_iterations+1)]

    def _draw_samples(self, num):
        """Compute `num` samples of the operator range."""
        V = self.A.source.random(num, distribution='normal')
        if self.iscomplex:
            V += 1j*self.A.source.random(num, distribution='normal')
        return self.A.apply(V)

    def _qr_update(self, Q, R, offset):
        r"""Update the QR decomposition.

        Q[:offset]R is assumed to be a QR decomposition.
        Q[offset:] contains new vectors that will be orthogonalized in place.

        Parameters
        ----------
        Q
            |VectorArray| of length `offset + num_new`.
        R
            |NumPy array| of shape `(offset, offset)`.
        offset
            A nonzero integer denoting the size of the previous QR decomposition.

        Returns
        -------
        R_updated
            |NumPy array| of shape `(offset+num_new, offset+num_new)` (the updated R factor).
        """
        product = self.range_product
        if self.qr_method == 'gram_schmidt':
            _, _R = gram_schmidt(
                Q, product=product, atol=0, rtol=0, offset=offset, copy=False, return_R=True, **self.qr_opts
            )
        elif self.qr_method == 'shifted_chol_qr':
            _, _R = shifted_chol_qr(Q, product=product, offset=offset, copy=False, return_R=True, **self.qr_opts)
        if len(Q) == offset:
            raise ValueError('Basis extension broke down before convergence.')
        _R[:offset, :offset] = R
        return _R

    def _bs18_estimator(self):
        A, range_product, num_testvecs = self.A, self.range_product, self.num_testvecs

        if self.lambda_min is None:
            source_product = self.source_product
            if source_product is None:
                self.lambda_min = 1
            else:
                assert source_product is not None
                self.lambda_min = eigs(source_product, sigma=0, which='LM', k=1)[0][0].real

        if len(self.Omega) == 0:
            self.Omega.append(self._draw_samples(num_testvecs))
            assert len(self.Omega) == num_testvecs

        if len(self.Q[-1]) > self.estimator_last_basis_size:
            # in an older implementation, we used re-orthogonalization here, i.e,
            # projecting onto Q[-1] instead of new_basis_vecs
            # should not be needed in most cases. add an option?
            new_basis_vecs = self.Q[-1][self.estimator_last_basis_size:]
            self.Omega -= new_basis_vecs.lincomb(new_basis_vecs.inner(self.Omega, product=range_product))
            self.estimator_last_basis_size += len(new_basis_vecs)

        testfail = self.failure_tolerance / min(A.source.dim, A.range.dim)
        testlimit = np.sqrt(2. * self.lambda_min) * erfinv(testfail**(1. / num_testvecs))
        maxnorm = np.max(self.Omega.norm(range_product))
        self.last_estimated_error = maxnorm / testlimit
        return self.last_estimated_error

    def _loo_estimator(self):
        # the implementation is based on Program SM5 in the supplementary material of ET24.
        if len(self.Q[-1]) > self.estimator_last_basis_size:
            R = np.linalg.multi_dot(self.R[::-1]) if len(self.R) > 1 else self.R[0]
            G = spla.get_lapack_funcs('trtri', dtype=self.R[0].dtype)(R)[0].T
            g = spla.norm(G, axis=0)  # norm of rows of R^{-1} / columns of R^{-*}
            if self.power_iterations == 0:
                error = np.sqrt(np.sum(1/g**2)/len(self.Omega))
            else:
                Q = self.Q[-1]
                T = G / g
                QZ = Q.inner(self.Omega)
                error = spla.norm(
                    (self.Omega+Q.lincomb(T*np.diag(T.T@QZ)-QZ)
                     ).norm()) / np.sqrt(len(self.Omega))
            self.last_estimated_error = error
            self.estimator_last_basis_size = len(self.Q[-1])
        return self.last_estimated_error

    def find_range(self, basis_size=None, tol=None):
        """Find the range of A.

        Parameters
        ----------
        basis_size
            Maximum dimension of range approximation.
        tol
            Error tolerance for the algorithm.

        Returns
        -------
        Q
            |VectorArray| which contains the basis, whose span approximates the range of A.
        """
        A, A_adj, Q, R = self.A, self.A_adj, self.Q, self.R

        if basis_size is None and tol is None:
            raise ValueError('Must specify basis_size or tol.')

        if basis_size is not None and basis_size <= len(Q[-1]):
            self.logger.info('Smaller basis size requested than already computed.')
            return Q[-1][:basis_size].copy()

        if tol is not None and tol >= self.last_estimated_error:
            self.logger.info('Tolerance larger than last estimated error. Returning existing basis.')
            return Q[-1].copy()


        while True:
            # termination criteria
            if basis_size is not None and basis_size <= len(Q[-1]):
                self.logger.info('Prescribed basis size reached.')
                break

            if tol is not None:  # error estimator is only evaluated when needed
                estimated_error = self.estimate_error()
                self.logger.info(f'Estimated error: {estimated_error}')
                if estimated_error < tol:
                    self.logger.info('Prescribed error tolerance reached.')
                    break

            # compute new basis vectors
            block_size = (self.block_size if self.block_size is not None else
                          1 if tol is not None else
                          basis_size)
            if basis_size is not None:
                block_size = min(block_size, basis_size - len(Q[-1]))

            V = self._draw_samples(block_size)
            if self.error_estimator == 'loo':
                self.Omega.append(V)

            current_len = len(Q[0])
            Q[0].append(V)
            R[0] = self._qr_update(Q[0], R[0], current_len)

            # power iterations
            for i in range(1, len(Q)):
                with self.logger.block(f'Power iteration {i} ...'):
                    V = Q[i-1][current_len:]
                    current_len = len(Q[i])
                    Q[i].append(A.apply(A_adj.apply(V)))
                    R[i] = self._qr_update(Q[i], R[i], current_len)

        if basis_size is not None and basis_size < len(Q[-1]):
            return Q[-1][:basis_size].copy()
        else:
            # special case to avoid deep copy of array
            return Q[-1].copy()


class RandomizedSVD(BasicObject):
    r"""Randomized SVD of an |Operator| based on :cite:`SHB21`.

    Viewing the |Operator| :math:`A` as an :math:`m` by :math:`n` matrix, this method computes and
    returns the randomized generalized singular value decomposition of `A` according to
    :cite:`SHB21`:

    .. math::

        A = U \Sigma V^{-1},

    where the inner product on the range :math:`\mathbb{R}^m` is given by

    .. math::

        (x, y)_R = x^TRy

    and the inner product on the source :math:`\mathbb{R}^n` is given by

    .. math::

        (x, y)_S = x^TSy.

    Note that :math:`U` is :math:`R`-orthogonal, i.e. :math:`U^TRU=I`
    and :math:`V` is :math:`S`-orthogonal, i.e. :math:`V^TSV=I`.
    In particular, :math:`V^{-1}=V^TS`.

    Parameters
    ----------
    A
        The |Operator| for which the randomized SVD is to be computed.
    range_product
        Range product |Operator| :math:`R` w.r.t. which the randomized SVD is computed.
    source_product
        Source product |Operator| :math:`S` w.r.t. which the randomized SVD is computed.
    power_iterations
        The number of power iterations to increase the relative weight of the larger singular
        values.
    low_rank_svd_method
        SVD algorithm to use on the computed low-rank approximation of :math:`A`.
    rrf_args
        Dict of additional arguments that are passed to :class:`RandomizedRangeFinder`.
    """

    @defaults('power_iterations', 'low_rank_svd_method')
    def __init__(self, A, range_product=None, source_product=None, power_iterations=0,
                 low_rank_svd_method='qr_svd', rrf_args=None):
        assert low_rank_svd_method in SVD_VA_METHODS

        self.A = A
        self.range_product = range_product
        self.source_product = source_product
        self.power_iterations = power_iterations
        self.low_rank_svd_method = low_rank_svd_method
        self.rrf_args = rrf_args

        self.range_finder = RandomizedRangeFinder(A, range_product=range_product, source_product=source_product,
                                                  power_iterations=power_iterations, **(rrf_args or {}))
        self.B = A.source.empty()

    @defaults('rtol', 'atol', 'l2_err', 'oversampling')
    def compute_svd(self, n=None, rtol=4e-8, atol=0., l2_err=0., oversampling=20, rrf_tol=None):
        r"""Compute the SVD.

        Parameters
        ----------
        n
            The number of singular values and singular vectors which are to be computed.
        rtol
            Relative truncation error tolerance for the low-rank SVD.
            See :func:`~pymor.algorithms.svd_va.method_of_snapshots` for a detailed description.
        atol
            Absolute truncation error tolerance for the low-rank SVD.
            See :func:`~pymor.algorithms.svd_va.method_of_snapshots` for a detailed description.
        l2_err
            :math:`\ell^2` error bound for the low-rank SVD:
            See :func:`~pymor.algorithms.svd_va.method_of_snapshots` for a detailed description.
        power_iterations
            The number of power iterations to increase the relative weight of the larger singular
            values.
        oversampling
            The number of samples that are drawn in addition to the desired basis size in the
            randomized range approximation process. Only used when `n` is specified.
        rrf_tol
            Error tolerance for computing a low-rank approximation of :math:`A` using
            :class:`RandomizedRangeFinder`.

        Returns
        -------
        U
            |VectorArray| containing the computed left singular vectors.
        s
            One-dimensional |NumPy array| of the computed singular values.
        V
            |VectorArray| containing the computed right singular vectors.
        """
        A, range_product, source_product = self.A, self.range_product, self.source_product
        assert n is None or (0 <= n <= max(A.source.dim, A.range.dim))
        assert 0 <= oversampling
        assert n is not None or rrf_tol is not None
        if n is not None and oversampling > max(A.source.dim, A.range.dim) - n:
            self.logger.warning('Oversampling parameter is too large!')
            oversampling = max(A.source.dim, A.range.dim) - n
            self.logger.info(f'Setting oversampling to {oversampling} and proceeding ...')

        if range_product is None:
            range_product = IdentityOperator(A.range)
        if source_product is None:
            source_product = IdentityOperator(A.source)

        if A.source.dim == 0 or A.range.dim == 0:
            return A.source.empty(), np.array([]), A.range.empty()

        with self.logger.block('Approximating basis for the operator range ...'):
            Q = self.range_finder.find_range(basis_size=(n+oversampling if n is not None else None), tol=rrf_tol)

        with self.logger.block(f'Computing transposed SVD in the reduced space ({len(Q)}x{Q.dim})...'):
            if len(self.B) < len(Q):
                self.B.append(source_product.apply_inverse(A.apply_adjoint(range_product.apply(Q[len(self.B):]))),
                              remove_from_other=True)
            B = self.B[:len(Q)]
            svd = SVD_VA_METHODS[self.low_rank_svd_method]
            V, s, Uh_b = svd(B, product=source_product, modes=n, rtol=rtol, atol=atol, l2_err=l2_err)

        with self.logger.block('Backprojecting the left'
                          f'{" " if isinstance(range_product, IdentityOperator) else " generalized "}'
                          f'singular vector{"s" if len(s) > 1 else ""} ...'):
            U = Q.lincomb(Uh_b.T)

        return U, s, V


def randomized_svd(A, n=None, *, rtol=None, atol=None, l2_err=None, rrf_tol=None,
                   range_product=None, source_product=None, power_iterations=None, oversampling=None,
                   low_rank_svd_method=None, rrf_args=None):
    r"""Randomized SVD of an |Operator|.

    This is just a wrapper for :class:`RandomizedSVD`.
    """
    svd_alg = RandomizedSVD(A, range_product=range_product, source_product=source_product,
                            power_iterations=power_iterations, low_rank_svd_method=low_rank_svd_method,
                            rrf_args=rrf_args)
    return svd_alg.compute_svd(n, rtol=rtol, atol=atol, l2_err=l2_err, oversampling=oversampling, rrf_tol=rrf_tol)


@defaults('n', 'oversampling', 'power_iterations')
def randomized_ghep(A, E=None, n=6, power_iterations=0, oversampling=20, single_pass=False, return_evecs=False):
    r"""Approximates a few eigenvalues of a Hermitian linear |Operator| with randomized methods.

    Approximates `modes` eigenvalues `w` with corresponding eigenvectors `v` which solve
    the eigenvalue problem

    .. math::
        A v_i = w_i v_i

    or the generalized eigenvalue problem

    .. math::
        A v_i = w_i E v_i

    if `E` is not `None`.

    This method is an implementation of algorithms 6 and 7 in :cite:`SJK16`.

    Parameters
    ----------
    A
        The Hermitian linear |Operator| for which the eigenvalues are to be computed.
    E
        The Hermitian |Operator| which defines the generalized eigenvalue problem.
    n
        The number of eigenvalues and eigenvectors which are to be computed. Defaults to 6.
    power_iterations
        The number of power iterations to increase the relative weight
        of the larger singular values. Ignored when `single_pass` is `True`.
    oversampling
        The number of samples that are drawn in addition to the desired basis size in the
        randomized range approximation process.
    single_pass
        If `True`, computes the GHEP where only one set of matvecs Ax is required, but at the
        expense of lower numerical accuracy.
        If `False`, the method performs two sets of matvecs Ax (default).
    return_evecs
        If `True`, the eigenvectors are computed and returned. Defaults to `False`.

    Returns
    -------
    w
        A 1D |NumPy array| which contains the computed eigenvalues.
    V
        A |VectorArray| which contains the computed eigenvectors.
    """
    logger = getLogger('pymor.algorithms.rand_la.randomized_ghep')

    assert isinstance(A, Operator)
    assert A.linear
    assert not A.parametric
    assert A.source == A.range
    assert 0 <= n <= max(A.source.dim, A.range.dim)
    assert 0 <= oversampling
    assert power_iterations >= 0

    if E is None:
        E = IdentityOperator(A.source)
    else:
        assert isinstance(E, Operator)
        assert E.linear
        assert not E.parametric
        assert E.source == E.range
        assert E.source == A.source

    if A.source.dim == 0 or A.range.dim == 0:
        return A.source.empty(), np.array([]), A.range.empty()

    if oversampling > max(A.source.dim, A.range.dim) - n:
        logger.warning('Oversampling parameter is too large!')
        oversampling = max(A.source.dim, A.range.dim) - n
        logger.info(f'Setting oversampling to {oversampling} and proceeding ...')

    if single_pass:
        with logger.block('Approximating basis for the operator source/range (single pass) ...'):
            W = A.source.random(n+oversampling, distribution='normal')
            Y_bar = A.apply(W)
            Y = E.apply_inverse(Y_bar)
            Q = gram_schmidt(Y, product=E)
        with logger.block('Projecting operator onto the reduced space ...'):
            X = E.apply2(W, Q)
            X_lu = spla.lu_factor(X)
            T = spla.lu_solve(X_lu, spla.lu_solve(X_lu, W.inner(Y_bar)).T).T
    else:
        with logger.block('Approximating basis for the operator source/range ...'):
            C = InverseOperator(E) @ A
            RRF = RandomizedRangeFinder(C, power_iterations=power_iterations, range_product=E, source_product=E,
                                        A_adj=C)
            Q = RRF.find_range(n+oversampling)
        with logger.block('Projecting operator onto the reduced space ...'):
            T = A.apply2(Q, Q)

    if return_evecs:
        with logger.block(f'Computing the{" " if isinstance(E, IdentityOperator) else " generalized "}'
                          f'eigenvalue{"s" if n > 1 else ""} and eigenvector{"s" if n > 1 else ""} '
                          'in the reduced space ...'):
            w, Vr = spla.eigh(T, subset_by_index=(T.shape[1]-n, T.shape[0]-1))
        with logger.block('Backprojecting the'
                          f'{" " if isinstance(E, IdentityOperator) else " generalized "}'
                          f'eigenvector{"s" if n > 1 else ""} ...'):
            V = Q.lincomb(Vr[:, ::-1])
        return w[::-1], V
    else:
        with logger.block(f'Computing the{" " if isinstance(E, IdentityOperator) else " generalized "}'
                          f'eigenvalue{"s" if n > 1 else ""} in the reduced space ...'):
            return spla.eigh(T, subset_by_index=(T.shape[1]-n, T.shape[0]-1), eigvals_only=True)[::-1]
