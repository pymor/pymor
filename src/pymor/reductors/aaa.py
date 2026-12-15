# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Parametric Adaptive Antoulas-Anderson (AAA) reductor."""

import itertools

import numpy as np
import scipy.linalg as spla

from pymor.algorithms.loewner import complete_conjugate_pairs, loewner_matrix_nd, sample_transfer_function
from pymor.bindings.scipy import svd_lapack_driver
from pymor.core.base import BasicObject
from pymor.models.iosys import LTIModel
from pymor.models.transfer_function import TransferFunction
from pymor.parameters.base import Parameters
from pymor.tools.random import new_rng


class PAAAReductor(BasicObject):
    """Reductor implementing the parametric AAA algorithm.

    The reductor implements the parametric AAA algorithm using sampled data. Use
    :meth:`generate_samples` to generate data from a model beforehand.
    MIMO and non-parametric data is accepted. See
    :cite:`NST18` for the non-parametric and :cite:`CRBG23` for the parametric version of
    the algorithm. The reductor computes approximations based on the multivariate barycentric
    form :math:`H(s,p,...)` (see :func:`~pymor.reductors.aaa.make_bary_func`), where
    the inputs :math:`s,p,...` are referred to as the variables. Further, :math:`s` is
    the Laplace variable and :math:`p` as well as other remaining inputs are parameters.

    .. note::
        The dimension of the Loewner matrix which will be assembled in the algorithm has
        `len(sampling_values[0])*...*len(sampling_values[-1])` rows. This reductor should
        only be used with a low number of variables.

    Parameters
    ----------
    sampling_values
        Values where sample data has been evaluated.
        Sampling values are represented as a list of |NumPy arrays| such that `sampling_values[i]`
        corresponds to sampling values of the `i`-th variable given as a |NumPy array|. The first
        variable is the Laplace variable. In the non-parametric case (i.e., the only variable is
        the Laplace variable) this can also be a |NumPy array| representing the sampling values.
    samples
        Data sampled at the values specified in `sampling_values` as a |NumPy array|.
        Samples are represented as a tensor `S`. E.g., for 3 inputs `S[i,j,k]` corresponds to the
        sampled value at `(sampling_values[0][i],sampling_values[1][j],sampling_values[2][k])`.
        The samples (i.e., `S[i,j,k]`) can be scalars or 2-dimensional |NumPy arrays|. E.g.,
        in the MIMO case `S[i,j,k]` represents a matrix of dimension `dim_output` times `dim_input`.
    force_real
        Whether to compute complex conjugates of first sampling variables and enforce
        interpolation in complex conjugate pairs (allows for constructing real system matrices).
    nsp_tol
        Tolerance for null space of higher-dimensional Loewner matrix to check for
        interpolation or convergence.
    post_process
        Whether to do post-processing or not. If the Loewner matrix has a null space
        of dimension greater than 1, it is assumed that the algorithm converged to
        a non-minimal order interpolant which may cause numerical issues. In this case,
        the post-processing procedure computes an interpolant of minimal order.
    L_rk_tol
        Tolerance for ranks of 1-D Loewner matrices computed in post-processing.
    parameters
        Optional |Parameters| or parameter-dimension mapping for the resulting transfer function.
        Defaults to a single vector parameter named `p`. Parameter sampling axes follow the
        order used by :meth:`~pymor.parameters.base.Mu.to_numpy`.
    """

    generate_samples = staticmethod(sample_transfer_function)

    itpl_part: list[list[int]]
    """Indices of the interpolated values for each variable.

    A nested list such that `itpl_part[i]` corresponds to indices of interpolated values
    with respect to the `i`-th variable. I.e., `self.sampling_values[i][itpl_part[i]]`
    represents a list of all interpolated samples of the `i`-th variable.
    """

    def __init__(self, sampling_values, samples, force_real=True, nsp_tol=1e-16, post_process=True,
                 L_rk_tol=1e-8, parameters=None):
        if isinstance(sampling_values, np.ndarray):
            sampling_values = [sampling_values]
        assert isinstance(sampling_values, list)
        assert all(isinstance(sv, np.ndarray) for sv in sampling_values)
        sampling_values = list(sampling_values)
        self.num_vars = len(sampling_values)
        self.samples = np.asarray(samples)
        assert self.samples.ndim in (self.num_vars, self.num_vars + 2), \
            'samples must contain sample data; use generate_samples to sample a model.'
        assert self.samples.shape[:self.num_vars] == tuple(map(len, sampling_values)), \
            'samples must match the sampling grid.'
        if self.samples.ndim == self.num_vars + 2 and self.samples.shape[-2:] == (1, 1):
            self.samples = self.samples.reshape(self.samples.shape[:-2])
        self._parameters = Parameters({'p': self.num_vars - 1} if parameters is None else parameters)
        assert self._parameters.dim == self.num_vars - 1, \
            'parameters must match the number of parameter sampling axes.'

        # add complex conjugate samples
        if force_real:
            sampling_values[0], self.samples = complete_conjugate_pairs(sampling_values[0], self.samples)

        # Transform samples for MIMO case
        if len(self.samples.shape) != len(sampling_values):
            assert len(self.samples.shape) == len(sampling_values) + 2
            self._dim_input = self.samples.shape[-1]
            self._dim_output = self.samples.shape[-2]
            rng = new_rng(0)
            if any(np.iscomplex(sampling_values[0])):
                w = 1j * rng.normal(scale=np.sqrt(2)/2, size=(self._dim_output,)) \
                    + rng.normal(scale=np.sqrt(2)/2, size=(self._dim_output,))
                v = 1j * rng.normal(scale=np.sqrt(2)/2, size=(self._dim_input,)) \
                    + rng.normal(scale=np.sqrt(2)/2, size=(self._dim_input,))
            else:
                w = rng.normal(size=(self._dim_output,))
                v = rng.normal(size=(self._dim_input,))
            w /= np.linalg.norm(w)
            v /= np.linalg.norm(v)
            samples_T = self.samples @ v @ w
            self.MIMO_samples = self.samples
            self.samples = samples_T
        else:
            self._dim_input = 1
            self._dim_output = 1

        self.sampling_values = sampling_values
        self.force_real = force_real
        self.nsp_tol = nsp_tol
        self.post_process = post_process
        self.L_rk_tol = L_rk_tol
        self.parameters = parameters

    def reduce(self, tol=1e-7, itpl_part=None, max_itpl=None):
        """Reduce using p-AAA.

        Parameters
        ----------
        tol
            Convergence tolerance for relative error of `rom` over the set of samples.
        itpl_part
            Initial partition for interpolation values. Should be `None` or a nested list
            such that `itpl_part[i]` corresponds to indices of interpolated values with
            respect to the `i`-th variable. I.e., `self.sampling_values[i][itpl_part[i]]`
            represents a list of all initially interpolated samples of the `i`-th variable.
            If `None` p-AAA will start with no interpolated values.
        max_itpl
            Maximum number of interpolation points to use with respect to each
            variable. Should be `None` or a list such that `self.num_vars == len(max_itpl)`.
            If `None` `max_itpl[i]` will be set to `len(self.sampling_values[i]) - 1`.

        Returns
        -------
        rom
            Reduced |TransferFunction| model.
        """
        svs = self.sampling_values
        samples = self.samples

        max_samples = np.max(np.abs(samples))
        rel_tol = tol * max_samples

        # initialize data partitions, error, max iterations
        err = np.inf
        if itpl_part is None:
            self.itpl_part = [[] for _ in range(self.num_vars)]
        else:
            assert len(itpl_part) == self.num_vars
            self.itpl_part = itpl_part
        if max_itpl is None:
            max_itpl = [len(s)-1 for s in svs]

        assert len(max_itpl) == len(svs)

        # start iteration with constant function
        bary_func = lambda *args: np.mean(samples)

        # iteration counter
        j = 0

        while any(len(i) < mi for i, mi in zip(self.itpl_part, max_itpl, strict=True)):

            # compute approximation error over entire sampled data set
            err_mat = np.empty(samples.shape)
            for idx, vals in zip(np.ndindex(*[len(sv) for sv in svs]), itertools.product(*svs), strict=True):
                err_mat[idx] = np.abs(np.squeeze(bary_func(*vals)) - samples[idx])

            # set errors to zero such that new interpolation points are consistent with max_itpl
            zero_idx = []
            for i in range(self.num_vars):
                if len(self.itpl_part[i]) >= max_itpl[i]:
                    zero_idx.append(list(range(samples.shape[i])))
                else:
                    zero_idx.append(self.itpl_part[i])
            err_mat[np.ix_(*zero_idx)] = 0
            err = np.max(err_mat)

            j += 1
            self.logger.info(f'Relative error at step {j}: {err/max_samples:.5e}, '
                             f'number of interpolation points {[len(ip) for ip in self.itpl_part]}')

            # stopping criterion based on relative approximation error
            if err <= rel_tol:
                break

            greedy_idx = np.unravel_index(err_mat.argmax(), err_mat.shape)
            for i in range(self.num_vars):
                if greedy_idx[i] not in self.itpl_part[i] and len(self.itpl_part[i]) < max_itpl[i]:
                    self.itpl_part[i].append(greedy_idx[i])

                    # perform double interpolation step to allow real state-space representation
                    if i == 0 and self.force_real and np.imag(svs[i][greedy_idx[i]]) != 0:
                        conj_sample = np.conj(svs[i][greedy_idx[i]])
                        conj_idx = np.where(svs[0] == conj_sample)[0]
                        self.itpl_part[i].append(conj_idx[0])

            # solve LS problem
            L = loewner_matrix_nd(svs, samples, self.itpl_part)

            _, S, V = spla.svd(L, full_matrices=False, lapack_driver=svd_lapack_driver())
            VH = V.T.conj()
            coefs = VH[:, -1]

            # post-processing for non-minimal interpolants
            d_nsp = np.sum(S/S[0] < self.nsp_tol)
            if d_nsp > 1:
                if self.post_process:
                    self.logger.info('Non-minimal order interpolant computed. Starting post-processing.')
                    pp_coefs = self._post_processing(d_nsp)
                    if pp_coefs is not None:
                        coefs = pp_coefs
                    else:
                        self.logger.warning('Post-processing failed. Consider reducing "L_rk_tol".')
                else:
                    self.logger.warning('Non-minimal order interpolant computed.')

            # update barycentric form
            itpl_samples = samples[np.ix_(*self.itpl_part)]
            itpl_samples = np.reshape(itpl_samples, -1)
            itpl_nodes = [sv[lp] for sv, lp in zip(svs, self.itpl_part, strict=True)]
            bary_func = make_bary_func(itpl_nodes, itpl_samples, coefs)

            if self.post_process and d_nsp >= 1:
                self.logger.info('Converged due to non-trivial null space of Loewner matrix after post-processing.')
                break

        # in MIMO case construct barycentric form based on matrix/vector samples
        if self._dim_input != 1 or self._dim_output != 1:
            itpl_samples = self.MIMO_samples[np.ix_(*self.itpl_part)]
            itpl_samples = np.reshape(itpl_samples, (-1, self._dim_output, self._dim_input))

        bary_func = make_bary_func(itpl_nodes, itpl_samples, coefs)

        if self.num_vars > 1:
            return TransferFunction(self._dim_input, self._dim_output,
                                    lambda s, mu: bary_func(s, *mu.to_numpy()),
                                    parameters=self._parameters)
        else:
            return TransferFunction(self._dim_input, self._dim_output, bary_func)

    def _post_processing(self, d_nsp):
        """Compute coefficients/partition to construct minimal interpolant."""
        max_idx = np.argmax([len(ip) for ip in self.itpl_part])
        max_rks = []
        for i in range(self.num_vars):
            max_rk = 0
            # we don't need to compute this max rank since we exploit nullspace structure
            if i == max_idx:
                max_rks.append(len(self.itpl_part[max_idx])-1)
                continue
            shapes = []
            for j in range(self.num_vars):
                if i != j:
                    shapes.append(self.samples.shape[j])
            # compute max ranks of all possible 1-D Loewner matrices
            for idc in itertools.product(*(range(s) for s in shapes)):
                l_idc = list(idc)
                l_idc.insert(i, slice(None))
                L = loewner_matrix_nd(
                    [self.sampling_values[i]], self.samples[tuple(l_idc)], [self.itpl_part[i]]
                )
                rk = np.linalg.matrix_rank(L, tol=self.L_rk_tol)
                if rk > max_rk:
                    max_rk = rk
            max_rks.append(max_rk)
        # exploit nullspace structure to obtain final max rank
        denom = np.prod([len(self.itpl_part[k])-max_rks[k] for k in range(len(self.itpl_part))])
        if denom == 0 or d_nsp % denom != 0:
            return None
        max_rks[max_idx] = len(self.itpl_part[max_idx]) - d_nsp // denom
        if max_rks[max_idx] < 0:
            return None
        for i in range(len(max_rks)):
            self.itpl_part[i] = self.itpl_part[i][0:max_rks[i]+1]

        # solve LS problem
        L = loewner_matrix_nd(self.sampling_values, self.samples, self.itpl_part)
        _, S, V = spla.svd(L, full_matrices=False, lapack_driver=svd_lapack_driver())
        VH = np.conj(V.T)
        coefs = VH[:, -1]

        return coefs


def make_bary_func(itpl_nodes, itpl_vals, coefs, removable_singularity_tol=1e-14):
    r"""Return function for (multivariate) barycentric form.

    The multivariate barycentric form for two variables is given by

    .. math::
        H(s,p) = \frac{\sum_{i=1}^{k}\sum_{j=1}^{q}\frac{\alpha_{ij}H(s_i,p_j)}{(s-s_i)(p-p_j)}}
            {\sum_{i=1}^{k}\sum_{j=1}^{q}\frac{\alpha_{ij}}{(s-s_i)(p-p_j)}}

    where for :math:`i=1,\ldots,k` and :math:`j=1,\ldots,q` we have that :math:`s_i` and :math:`p_j`
    are interpolation nodes, :math:`H(s_i,p_j)` are interpolation values and :math:`\alpha_{ij}`
    represent the barycentric coefficients. This implementation can also handle single-variable
    barycentric forms as well as barycentric forms with more than two variables.

    Parameters
    ----------
    itpl_nodes
        Nested list such that `itpl_nodes[i]` contains interpolation nodes of the
        `i`-th variable.
    itpl_vals
        Vector of interpolation values with `len(itpl_nodes[0])*...*len(itpl_nodes[-1])`
        entries.
    coefs
        Vector of barycentric coefficients with `len(itpl_nodes[0])*...*len(itpl_nodes[-1])`
        entries.
    removable_singularity_tol
        Tolerance for evaluating the barycentric function at a removable singularity
        and performing pole cancellation.

    Returns
    -------
    bary_func
        (Multi-variate) rational function in barycentric form.
    """
    def bary_func(*args):
        pd = 1
        # this loop is for pole cancellation which occurs at interpolation nodes
        for arg, itpl_node in zip(args, itpl_nodes, strict=True):
            d = arg - itpl_node
            d_zero = d[np.abs(d) < removable_singularity_tol]
            if len(d_zero) > 0:
                d_min_idx = np.argmin(np.abs(d))
                d = np.eye(len(d))[d_min_idx]
            else:
                d = 1 / d
            pd = np.kron(pd, d)
        coefs_pd = coefs * pd
        num = np.tensordot(coefs_pd, itpl_vals, axes=1)
        denom = np.sum(coefs_pd)
        nd = num / denom
        return np.atleast_2d(nd)

    return bary_func


class AAAReductor(BasicObject):
    """Reductor implementing the AAA algorithm.

    See :cite:`NST18` for the algorithm. This reductor uses a strictly proper barycentric form
    as the rational approximant and allows for computing the ROM as an |LTIModel|. See :cite:`AG23`
    for this version of the algorithm.

    .. note::
       In order to apply the AAA algorithm with a proper barycentric form the
       :class:`~pymor.reductors.aaa.PAAAReductor` can be used.

    Parameters
    ----------
    s
        |Numpy Array| of shape (n,) containing the frequencies.
    Hs
        |Numpy Array| of shape (n, p, m) for MIMO systems with p outputs and m inputs or
        |Numpy Array| of shape (n,) for SISO systems where the |Numpy Arrays| resemble the transfer
        function samples. Alternatively, |TransferFunction| or `Model` with `transfer_function`
        attribute.
    conjugate
        If `True` complex samples will always be interpolated in complex conjugate pairs. This
        allows for constructing real-valued state-space representations.
    """

    def __init__(self, s, Hs, conjugate=True):
        assert isinstance(s, np.ndarray)
        if hasattr(Hs, 'transfer_function'):
            Hs = Hs.transfer_function
        assert isinstance(Hs, (TransferFunction, np.ndarray, list))

        if isinstance(Hs, TransferFunction):
            Hss = np.empty((len(s), Hs.dim_output, Hs.dim_input), dtype=s[0].dtype)
            for i, ss in enumerate(s):
                Hss[i] = Hs.eval_tf(ss)
            if Hs.dim_output == 1 and Hs.dim_input == 1:
                Hss = np.squeeze(Hss)
            Hs = Hss
        else:
            assert Hs.shape[0] == len(s)

        # ensure that complex sampling values appear in complex conjugate pairs
        if conjugate:
            for i, ss in enumerate(s):
                if np.conj(ss) not in s:
                    s = np.append(s, np.conj(ss))
                    Hs = np.append(Hs, np.conj(Hs[i])[np.newaxis, ...], axis=0)

        if len(Hs.shape) > 1:
            self._dim_output = Hs.shape[1]
            self._dim_input = Hs.shape[2]
            if self._dim_input == self._dim_output == 1:
                Hs = np.squeeze(Hs)
            else:
                rng = new_rng(0)
                w = rng.normal(size=(self._dim_output,))
                v = rng.normal(size=(self._dim_input,))
                w /= np.linalg.norm(w)
                v /= np.linalg.norm(v)
                self.MIMO_Hs = Hs
                self.Hs = Hs @ v @ w
        else:
            self._dim_output = 1
            self._dim_input = 1

        self.__auto_init(locals())

    def reduce(self, tol=1e-7, itpl_part=None, max_itpl=None, rom_form='LTI'):
        """Reduce using AAA.

        Parameters
        ----------
        tol
            Convergence tolerance for relative error of `rom` over the set of samples.
        itpl_part
            Initial partition for interpolation values. Should be `None` or a list with indices
            for interpolated data. If `None` AAA will start with no interpolated values.
        max_itpl
            Maximum number of interpolation points to use.
        rom_form
            Can either be `'barycentric'` or `'lti'`. In the first case the returned reduced
            model is a |TransferFunction| in the latter case the reduced model is an |LTIModel|.

        Returns
        -------
        rom
            Reduced |TransferFunction| or |LTIModel| instance.
        """
        if itpl_part is None:
            self.itpl_part = []
            ls_part = range(len(self.s))
        else:
            self.itpl_part = itpl_part
            ls_part = sorted(set(range(len(self.s))) - set(self.itpl_part))

        if max_itpl is None or max_itpl > len(self.s)-1:
            max_itpl = len(self.s)-1

        max_Hs = np.max(np.abs(self.Hs))
        rel_tol = tol * max_Hs

        err = np.inf

        # Define ROM with constant output
        tf = np.vectorize(lambda s: np.mean(self.Hs))

        j = 0
        r = 0

        while len(self.itpl_part) < max_itpl:

            # compute approximation error over LS partition of sampled data
            errs = np.array([np.abs(tf(self.s[i]) - self.Hs[i]) for i in ls_part])

            # errors for greedy selection
            ls_part_idx = np.argmax(errs)
            greedy_val = self.s[ls_part][ls_part_idx]
            greedy_idx = int(np.argwhere(self.s == greedy_val)[0])

            err = np.max(errs)

            j += 1
            self.logger.info(f'Step {j} relative H(s) error: {err / max_Hs:.5e}, interpolation points {r}')

            if err < rel_tol and len(self.itpl_part) > 0:
                break

            # add greedy search result to interpolation set
            self.itpl_part.append(greedy_idx)
            if self.conjugate and np.imag(self.s[greedy_idx]) != 0:
                conj_sample = np.conj(self.s[greedy_idx])
                conj_idx = np.argwhere(self.s == conj_sample)[0]
                self.itpl_part.append(int(conj_idx))

            ls_part = sorted(set(range(len(self.s))) - set(self.itpl_part))
            r = len(self.itpl_part)

            # compute Loewner matrices
            L = nd_loewner(self.Hs, [self.s], [self.itpl_part])

            # solve LS problem and define data for barycentric form
            coefs = -spla.pinv(L) @ self.Hs[ls_part]
            itpl_vals = self.Hs[self.itpl_part]
            itpl_nodes = self.s[self.itpl_part]

            tf = make_strictly_proper_bary_func(itpl_nodes, itpl_vals, coefs)

        if rom_form == 'barycentric':
            if self._dim_input != 1 or self._dim_output != 1:
                itpl_vals = self.MIMO_Hs[self.itpl_part]
                MIMO_tf = make_strictly_proper_bary_func(itpl_nodes, itpl_vals, coefs)
                rom = TransferFunction(self._dim_input, self._dim_output, MIMO_tf)
            else:
                rom = TransferFunction(self._dim_input, self._dim_output, tf)
        else:
            if self.conjugate:
                T = np.zeros((r, r), dtype=np.complex_)
                for i in range(r):
                    if self.s[self.itpl_part][i].imag == 0:
                        T[i, i] = 1
                    else:
                        j = np.argmin(np.abs(self.s[self.itpl_part] - self.s[self.itpl_part][i].conjugate()))
                        if i < j:
                            T[i, i] = 1
                            T[i, j] = 1
                            T[j, i] = -1j
                            T[j, j] = 1j

                T = (np.sqrt(2) / 2) * T

            if self._dim_input != 1 or self._dim_output != 1:
                itpl_vals = self.MIMO_Hs[self.itpl_part]
                r = len(self.itpl_part)
                Im = np.eye(self._dim_input)
                Cr = np.empty((self._dim_output,r*self._dim_input), dtype=itpl_vals.dtype)
                for i in range(r):
                    Cr[:,self._dim_input*i:self._dim_input*(i+1)] = itpl_vals[i,:]
                L = np.diag(itpl_nodes)
                e = np.ones((1, r))

                if self.conjugate:
                    Br = np.kron(coefs @ T.T, Im).T.real
                    Cr = (Cr @ np.kron(T.conj().T,Im)).real
                    Ar = np.kron(T @ (L - np.outer(coefs,e)) @ T.conj().T, Im).real
                else:
                    Br = np.kron(coefs, Im).T
                    Ar = np.kron(L - np.outer(coefs,e), Im)
            else:
                r = len(self.itpl_part)
                b = coefs
                Cr = itpl_vals
                L = np.diag(itpl_nodes)
                e = np.ones((1, r))
                Ar = L - np.outer(b,e)
                Br = b[:, np.newaxis]

                if self.conjugate:
                    Ar = (T @ Ar @ T.conj().T).real
                    Br = (T @ Br).real
                    Cr = (Cr @ T.conj().T).real

            rom = LTIModel.from_matrices(Ar, Br, Cr)

        return rom

def make_strictly_proper_bary_func(itpl_nodes, itpl_vals, coefs, removable_singularity_tol=1e-14):
    r"""Return function for strictly proper barycentric form.

    Returns
    -------
    bary_func
        Rational function in strictly proper barycentric form.
    """
    def bary_func(s):
        d = s - itpl_nodes
        d_zero = d[np.abs(d) < removable_singularity_tol]
        # if interpolation occurs simply return interpolation value
        if len(d_zero) > 0:
            d_min_idx = np.argmin(np.abs(d))
            return np.atleast_2d(itpl_vals[d_min_idx])
        di = 1 / d
        coefs_di = coefs * di
        N = np.tensordot(coefs_di,  itpl_vals, axes=1)
        D = np.sum(coefs_di)
        return np.atleast_2d(N / (D + 1))

    return bary_func
