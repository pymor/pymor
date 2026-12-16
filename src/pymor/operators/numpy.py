# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""|Operators| operating on |NumPy| arrays.

The following |NumPy|-based |Operators| are provided:

- |NumpyMatrixOperator| wraps a 2D |NumPy array| as an |Operator|.
- |NumpyMatrixBasedOperator| should be used as base class for all |Operators|
  which assemble into a |NumpyMatrixOperator|.
- |NumpyGenericOperator| wraps an arbitrary Python function between
  |NumPy arrays| as an |Operator|.
- |NumpyCirculantOperator| matrix-free operator of a circulant matrix.
- |NumpyToeplitzOperator| matrix-free operator of a Toeplitz matrix.
- |NumpyHankelOperator| matrix-free operator of a Hankel matrix.
"""

from collections.abc import Callable, Mapping
from functools import reduce
from typing import Any, cast

import numpy as np
import scipy.sparse as sps
from scipy.fft import fft, ifft, irfft, rfft
from scipy.io import mmwrite, savemat

from pymor.bindings.scipy import ScipyLUSolveSolver, ScipySpSolveSolver
from pymor.core.base import abstractmethod
from pymor.core.cache import CacheableObject, cached
from pymor.core.defaults import defaults
from pymor.core.typing import Complex, NumpyMatrix
from pymor.operators.interface import Operator
from pymor.parameters.base import Mu
from pymor.solvers.interface import Solver
from pymor.vectorarrays.numpy import NumpyVectorArray, NumpyVectorSpace


class NumpyGenericOperator(Operator[NumpyVectorArray, NumpyVectorArray]):
    """Wraps an arbitrary Python function between |NumPy arrays| as an |Operator|.

    Parameters
    ----------
    mapping
        The function to wrap. If `parameters` is `None`, the function is of
        the form `mapping(U)` and is expected to be vectorized. In particular::

            mapping(U).shape == (dim_range,) + U.shape[1:].

        If `parameters` is not `None`, the function has to have the signature
        `mapping(U, mu)`.
    adjoint_mapping
        The adjoint function to wrap. If `parameters` is `None`, the function is of
        the form `adjoint_mapping(U)` and is expected to be vectorized. In particular::

            adjoint_mapping(U).shape == (dim_source,) + U.shape[1:].

        If `parameters` is not `None`, the function has to have the signature
        `adjoint_mapping(U, mu)`.
    dim_source
        Dimension of the operator's source.
    dim_range
        Dimension of the operator's range.
    linear
        Set to `True` if the provided `mapping` and `adjoint_mapping` are linear.
    parameters
        The |Parameters| the operator depends on.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    source: NumpyVectorSpace
    range: NumpyVectorSpace

    def __init__(self, mapping: Callable[..., np.ndarray], adjoint_mapping: Callable[..., np.ndarray] | None = None,
                 dim_source: int = 1, dim_range: int = 1, linear: bool = False, parameters: Mapping[str, int] = {},
                 solver: Solver | None = None, name: str | None = None):
        self.parameters_own = parameters

        self.mapping = mapping
        self.adjoint_mapping = adjoint_mapping
        self.dim_source = dim_source
        self.dim_range = dim_range
        self.linear = linear
        self.parameters = parameters
        self.solver = solver
        self.name = name

        self.source = NumpyVectorSpace(dim_source)
        self.range = NumpyVectorSpace(dim_range)

    def apply(self, U: NumpyVectorArray, mu: Mu | None = None) -> NumpyVectorArray:
        assert U in self.source
        assert self.parameters.assert_compatible(mu)
        if self.parametric:
            return self.range.make_array(self.mapping(U.to_numpy(), mu=mu))
        else:
            return self.range.make_array(self.mapping(U.to_numpy()))

    def apply_adjoint(self, V: NumpyVectorArray, mu: Mu | None = None) -> NumpyVectorArray:
        if self.adjoint_mapping is None:
            raise ValueError('NumpyGenericOperator: adjoint mapping was not defined.')
        assert V in self.range
        assert self.parameters.assert_compatible(mu)
        v = V.to_numpy()
        if self.parametric:
            return self.source.make_array(self.adjoint_mapping(v, mu=mu))
        else:
            return self.source.make_array(self.adjoint_mapping(v))


class NumpyMatrixBasedOperator(Operator[NumpyVectorArray, NumpyVectorArray]):
    """Base class for operators which assemble into a |NumpyMatrixOperator|."""

    source: NumpyVectorSpace
    range: NumpyVectorSpace

    linear = True
    sparse: bool | None = None
    """`True` if the operator assembles into a sparse matrix.

    `False` if the operator assembles into a dense matrix, `None` if unknown.
    """

    @property
    def H(self) -> Operator[NumpyVectorArray, NumpyVectorArray]:
        if not self.parametric:
            return self.assemble().H
        else:
            return super().H

    @abstractmethod
    def _assemble(self, mu: Mu | None = None) -> NumpyMatrix:
        pass

    def assemble(self, mu: Mu | None = None) -> 'NumpyMatrixOperator':
        assert self.parameters.assert_compatible(mu)
        return NumpyMatrixOperator(self._assemble(mu), solver=self.solver, name=self.name)

    def apply(self, U: NumpyVectorArray, mu: Mu | None = None) -> NumpyVectorArray:
        return self.assemble(mu).apply(U)

    def apply_adjoint(self, V: NumpyVectorArray, mu: Mu | None = None) -> NumpyVectorArray:
        return self.assemble(mu).apply_adjoint(V)

    def as_range_array(self, mu: Mu | None = None) -> NumpyVectorArray:
        return self.assemble(mu).as_range_array()

    def as_source_array(self, mu: Mu | None = None) -> NumpyVectorArray:
        return self.assemble(mu).as_source_array()

    def export_matrix(self, filename: str, matrix_name: str | None = None, output_format: str = 'matlab',
                      mu: Mu | None = None) -> None:
        """Save the matrix of the operator to a file.

        Parameters
        ----------
        filename
            Name of output file.
        matrix_name
            The name, the output matrix is given. (Comment field is used in
            case of Matrix Market output_format.) If `None`, the |Operator|'s `name`
            is used, or `'matrix'` if the |Operator| has no name.
        output_format
            Output file format. Either `matlab` or `matrixmarket`.
        mu
            The |parameter values| to assemble the to be exported matrix for.
        """
        assert output_format in {'matlab', 'matrixmarket'}
        matrix = self.assemble(mu).matrix
        matrix_name = matrix_name or self.name or 'matrix'
        if output_format == 'matlab':
            savemat(filename, {matrix_name: matrix})
        else:
            # scipy-stubs: mmwrite only accepts the public sparse classes, not their common
            # base class _spbase
            mmwrite(filename, cast(np.ndarray | sps.spmatrix | sps.sparray, matrix), comment=matrix_name)


class NumpyMatrixOperator(NumpyMatrixBasedOperator):
    """Wraps a 2D |NumPy Array|, |SciPy spmatrix| or sparse array as an |Operator|.

    .. note::
        In the case of a |NumPy array|, the `apply_inverse` method by default
        uses `check_finite=True` and `check_cond=True`.
        Setting them to `False` (e.g., via `defaults`) can significantly speed
        up the computation, especially for smaller matrices.

    Parameters
    ----------
    matrix
        The |NumPy array|, |SciPy spmatrix| or
        :class:`SciPy sparse array <scipy.sparse.sparray>` which is to be wrapped.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    @defaults('default_dense_solver', 'default_sparse_solver')
    def __init__(self, matrix: NumpyMatrix, solver: Solver | None = None, name: str | None = None,
                 default_dense_solver=ScipyLUSolveSolver,
                 default_sparse_solver=ScipySpSolveSolver):
        assert matrix.ndim <= 2
        if matrix.ndim == 1:
            matrix = matrix.reshape((1, -1))
        if isinstance(matrix, np.ndarray):
            matrix.setflags(write=False)  # make numpy arrays read-only

        sparse = sps.issparse(matrix)
        solver = solver or (default_sparse_solver() if sparse else default_dense_solver())

        self.matrix = matrix
        self.solver = solver
        self.name = name
        self.default_dense_solver = default_dense_solver
        self.default_sparse_solver = default_sparse_solver

        self.source = NumpyVectorSpace(matrix.shape[1])
        self.range = NumpyVectorSpace(matrix.shape[0])
        self.sparse = sparse

    @classmethod
    def from_file(cls, path: str, key: str | None = None, solver: Solver | None = None,
                  name: str | None = None) -> 'NumpyMatrixOperator':
        from pymor.tools.io import load_matrix
        matrix = load_matrix(path, key=key)
        return cls(matrix, solver=solver, name=name or key or path)

    @property
    def H(self) -> 'NumpyMatrixOperator':
        matrix = self.matrix
        if not isinstance(matrix, np.ndarray):
            adjoint_matrix = matrix.transpose(copy=False).conj(copy=False)
        elif np.isrealobj(matrix):
            adjoint_matrix = matrix.T
        else:
            adjoint_matrix = matrix.T.conj()
        return self.with_(matrix=adjoint_matrix, solver=self._adjoint_solver)

    def _assemble(self, mu: Mu | None = None) -> NumpyMatrix:
        del mu  # unused
        return self.matrix

    def assemble(self, mu: Mu | None = None) -> 'NumpyMatrixOperator':
        del mu  # unused
        return self

    def as_range_array(self, mu: Mu | None = None) -> NumpyVectorArray:
        del mu  # unused
        if not isinstance(self.matrix, np.ndarray):
            return Operator.as_range_array(self)
        return self.range.from_numpy(self.matrix.copy())

    def as_source_array(self, mu: Mu | None = None) -> NumpyVectorArray:
        del mu  # unused
        if not isinstance(self.matrix, np.ndarray):
            return Operator.as_source_array(self)
        return self.source.from_numpy(self.matrix.T.copy()).conj()

    def apply(self, U: NumpyVectorArray, mu: Mu | None = None) -> NumpyVectorArray:
        del mu  # unused
        assert U in self.source
        if isinstance(self.matrix, np.ndarray):
            return self.range.make_array(np.matmul(self.matrix, U.to_numpy(), order='F'))
        else:
            return self.range.make_array(self.matrix.dot(U.to_numpy()))

    def apply_adjoint(self, V: NumpyVectorArray, mu: Mu | None = None) -> NumpyVectorArray:
        assert V in self.range
        return self.H.apply(V, mu=mu)

    def _assemble_lincomb(self, operators: list[Operator[NumpyVectorArray, NumpyVectorArray]],
                          coefficients: list[Complex], identity_shift: Complex = 0.,
                          name: str | None = None) -> 'NumpyMatrixOperator | None':
        if not all(isinstance(op, NumpyMatrixOperator) for op in operators):
            return None
        matrix_ops = cast(list[NumpyMatrixOperator], operators)  # all() does not narrow

        # _spbase does not define dtype, but all sparse array and matrix classes do
        common_mat_dtype = reduce(np.promote_types,
                                  (cast(Any, op.matrix).dtype for op in matrix_ops if hasattr(op, 'matrix')))
        common_coef_dtype = reduce(np.promote_types, (np.dtype(type(c)) for c in coefficients + [identity_shift]))
        common_dtype = np.promote_types(common_mat_dtype, common_coef_dtype)

        if coefficients[0] == 1:
            matrix = matrix_ops[0].matrix.astype(common_dtype)
        else:
            matrix = matrix_ops[0].matrix * coefficients[0]
            if cast(Any, matrix).dtype != common_dtype:  # see above
                matrix = matrix.astype(common_dtype)

        for op, c in zip(matrix_ops[1:], coefficients[1:], strict=True):
            if c == 1:
                try:
                    matrix += op.matrix
                except NotImplementedError:
                    matrix = matrix + op.matrix
            elif c == -1:
                try:
                    matrix -= op.matrix
                except NotImplementedError:
                    matrix = matrix - op.matrix
            else:
                try:
                    matrix += (op.matrix * c)
                except NotImplementedError:
                    matrix = matrix + (op.matrix * c)

        if identity_shift != 0:
            # use a Python scalar, as SciPy's sparse classes are not typed for multiplication
            # with NumPy scalars
            shift = float(identity_shift.real) if identity_shift.imag == 0 else complex(identity_shift)
            if isinstance(matrix, np.ndarray):
                matrix += (np.eye(matrix.shape[0]) * shift)
            else:
                try:
                    matrix += sps.eye(matrix.shape[0]).multiply(shift)
                except NotImplementedError:
                    matrix = matrix + sps.eye(matrix.shape[0]).multiply(shift)

        return NumpyMatrixOperator(matrix, name=name)

    def _format_repr(self, max_width, verbosity, override={}):
        if not isinstance(self.matrix, np.ndarray):
            matrix_repr = f'<{self.range.dim}x{self.source.dim} sparse, {self.matrix.nnz} nnz>'
        else:
            matrix_repr = f'<{self.range.dim}x{self.source.dim} dense>'
        return super()._format_repr(max_width, verbosity, override={'matrix': matrix_repr} | override)


class NumpyCirculantOperator(Operator[NumpyVectorArray, NumpyVectorArray], CacheableObject):
    r"""Matrix-free representation of a (block) circulant matrix by a |NumPy Array|.

    A (block) circulant matrix is a special kind of (block) Toeplitz matrix which is (block) square
    and completely determined by its first (matrix-valued) column via

    .. math::
        C =
            \begin{bmatrix}
                c_1    & c_n    & c_{n-1} & \cdots & \cdots & c_2 \\
                c_2    & c_1    & c_n     &        &        & \vdots \\
                c_3    & c_2    & \ddots  &        &        & \vdots \\
                \vdots &        &         & \ddots & c_n    & c_{n-1} \\
                \vdots &        &         & c_2    & c_1    & c_n \\
                c_n    & \cdots & \cdots  & c_3    & c_2    & c_1
            \end{bmatrix} \in \mathbb{C}^{np \times nm},

    where the so-called circulant vector :math:`c \in \mathbb{C}^{n\times p\times m}` denotes
    the first (matrix-valued) column of the matrix. The matrix :math:`C` as seen above is not
    explicitly constructed, only `c` is stored. Efficient matrix-vector multiplications are realized
    with DFT in the class' `apply` method. See :cite:`GVL13` Chapter 4.8.2. for details.

    Parameters
    ----------
    c
        The |NumPy array| of shape `(n)` or `(n, p, m)` that defines the circulant vector.
    name
        Name of the operator.
    """

    source: NumpyVectorSpace
    range: NumpyVectorSpace

    cache_region = 'memory'
    linear = True

    def __init__(self, c: np.ndarray, solver: Solver | None = None, name: str | None = None):
        assert isinstance(c, np.ndarray)
        if c.ndim == 1:
            c = c.reshape(-1, 1, 1)
        assert c.ndim == 3
        c.setflags(write=False)  # make numpy arrays read-only

        self.c = c
        self.solver = solver
        self.name = name

        n, p, m = c.shape
        self._arr = c
        self.linear = True
        self.source = NumpyVectorSpace(n*m)
        self.range = NumpyVectorSpace(n*p)

    @cached
    def _circulant(self) -> np.ndarray:
        return rfft(self._arr, axis=0) if np.isrealobj(self._arr) else fft(self._arr, axis=0)

    def _circular_matvec(self, vec: np.ndarray, output_dim: int | None = None,
                         adjoint: bool = False) -> np.ndarray:
        # the adjoint of a block circulant matrix is block circulant again
        # it can be applied with the same cached DFT by swapping the block indices and conjugating
        n, p, m = self._arr.shape
        if adjoint:
            p, m = m, p
        k = vec.shape[1]
        d = (self.source.dim if adjoint else self.range.dim) if output_dim is None else output_dim

        # use real arithmetic if possible
        isreal = np.isrealobj(self._arr) and np.isrealobj(vec)
        ismixed = np.isrealobj(self._arr) and np.iscomplexobj(vec)

        C = self._circulant()
        if ismixed:
            C = np.concatenate([C, C[1:n - C.shape[0] + 1].conj()[::-1]])

        if adjoint:
            C = C.transpose(0, 2, 1)

        dtype = float if isreal else complex
        y = np.empty((d, k), dtype=dtype, order='F')
        # the sum over the block columns is carried out in the frequency domain, so that only one
        # (inverse) DFT per block row/column and vector is needed
        # processing a few vectors at a time bounds the memory for temporaries and is cache-friendly
        chunk_size = 4
        for start in range(0, k, chunk_size):
            chunk = slice(start, start + chunk_size)
            x = vec[:, chunk].T.reshape(-1, n, m)
            X = rfft(x, axis=1) if isreal else fft(x, axis=1)
            # use C^H X = conj(C^T conj(X)) to avoid a conjugated copy of C
            if adjoint:
                np.conj(X, out=X)
            X = X.transpose(1, 2, 0)
            Y = C * X if p == m == 1 else C @ X
            if adjoint:
                np.conj(Y, out=Y)
            # setting n=n below is necessary to allow uneven lengths but considerably slower
            # Hankel operator will always pad to even length to avoid that
            Y = irfft(Y, n=n, axis=0) if isreal else ifft(Y, axis=0)
            y[:, chunk] = Y[:d // p].reshape(d, -1)
        return y

    def apply(self, U: NumpyVectorArray, mu: Mu | None = None) -> NumpyVectorArray:
        del mu  # unused
        assert U in self.source
        return self.range.make_array(self._circular_matvec(U.to_numpy()))

    def apply_adjoint(self, V: NumpyVectorArray, mu: Mu | None = None) -> NumpyVectorArray:
        del mu  # unused
        assert V in self.range
        return self.source.make_array(self._circular_matvec(V.to_numpy(), adjoint=True))

    @property
    def H(self) -> 'NumpyCirculantOperator':
        return self.with_(c=np.roll(self._arr.conj(), -1, axis=0)[::-1].transpose(0, 2, 1),
                          solver=self._adjoint_solver)


class NumpyToeplitzOperator(Operator[NumpyVectorArray, NumpyVectorArray]):
    r"""Matrix-free representation of a finite dimensional Toeplitz matrix by a |NumPy Array|.

    A finite dimensional Toeplitz operator can be represented by a (block) matrix with constant
    diagonals (diagonal blocks), i.e.:

    .. math::
        T =
            \begin{bmatrix}
                c_1    & r_2    & r_3    & \cdots & \cdots & r_n \\
                c_2    & c_1    & r_2    &        &        & \vdots \\
                c_3    & c_2    & \ddots &        &        & \vdots \\
                \vdots &        &        & \ddots & r_2    & r_3 \\
                \vdots &        &        & c_2    & c_1    & r_2 \\
                c_m    & \cdots & \cdots & c_3    & c_2    & c_1
            \end{bmatrix} \in \mathbb{C}^{np \times km},

    where :math:`c\in\mathbb{C}^{n\times p\times m}` and :math:`r\in\mathbb{C}^{k\times p\times m}`
    denote the first (matrix-valued) column and first (matrix-valued) row of the (block) Toeplitz
    matrix, respectively. The matrix :math:`T` as seen above is not explicitly
    constructed, only the arrays `c` and `r` are stored. The operator's `apply` method takes
    advantage of the fact that any (block) Toeplitz matrix can be embedded in a larger (block)
    circulant matrix to leverage efficient matrix-vector multiplications with DFT.

    Parameters
    ----------
    c
        The |NumPy array| of shape either `(n)` or `(n, p, m)` that defines the first column of the
        (block) Toeplitz matrix.
    r
        The |NumPy array|  of shape `(k,)` or `(k, p, m)` that defines the first row of the Toeplitz
        matrix. If supplied, its first entry `r[0]` has to be equal to `c[0]`.
        Defaults to `None`. If `r` is `None`, the behavior of :func:`scipy.linalg.toeplitz` is
        mimicked which sets `r = c.conj()` (except for the first entry).
    name
        Name of the operator.
    """

    source: NumpyVectorSpace
    range: NumpyVectorSpace

    linear = True

    def __init__(self, c: np.ndarray, r: np.ndarray | None = None, solver: Solver | None = None,
                 name: str | None = None):
        assert isinstance(c, np.ndarray)
        c = c.reshape(-1, 1, 1) if c.ndim == 1 else c
        assert c.ndim == 3
        if r is None:
            r = np.conjugate(c)
            r[0] = c[0]
        else:
            assert isinstance(r, np.ndarray)
            r = r.reshape(-1, 1, 1) if r.ndim == 1 else r
            assert r.ndim == 3
            assert c.shape[1:] == r.shape[1:]
            assert np.allclose(c[0], r[0])
        c.setflags(write=False)
        r.setflags(write=False)

        self.c = c
        self.r = r
        self.solver = solver
        self.name = name

        self._circulant = NumpyCirculantOperator(np.concatenate([c, r[:0:-1]]))
        _, p, m = self._circulant._arr.shape
        self.source = NumpyVectorSpace(m*r.shape[0])
        self.range = NumpyVectorSpace(p*c.shape[0])

    def apply(self, U: NumpyVectorArray, mu: Mu | None = None) -> NumpyVectorArray:
        del mu  # unused
        assert U in self.source
        n, _, m = self._circulant._arr.shape
        u = U.to_numpy()
        x = np.zeros((n*m, u.shape[1]), dtype=u.dtype, order='F')
        x[:self.source.dim] = u
        return self.range.make_array(self._circulant._circular_matvec(x, self.range.dim))

    def apply_adjoint(self, V: NumpyVectorArray, mu: Mu | None = None) -> NumpyVectorArray:
        del mu  # unused
        assert V in self.range
        # T = R C P with zero padding P and restriction R, hence T^H = P^H C^H R^H
        n, p, _ = self._circulant._arr.shape
        v = V.to_numpy()
        y = np.zeros((n*p, v.shape[1]), dtype=v.dtype, order='F')
        y[:self.range.dim] = v
        return self.source.make_array(
            self._circulant._circular_matvec(y, self.source.dim, adjoint=True))

    @property
    def H(self) -> 'NumpyToeplitzOperator':
        return self.with_(c=self.r.conj().transpose(0, 2, 1), r=self.c.conj().transpose(0, 2, 1),
                          solver=self._adjoint_solver)


class NumpyHankelOperator(Operator[NumpyVectorArray, NumpyVectorArray]):
    r"""Matrix-free representation of a finite dimensional Hankel operator by a |NumPy Array|.

    A finite dimensional Hankel operator can be represented by a (block) matrix with constant
    anti-diagonals (anti-diagonal blocks), i.e.:

    .. math::
        H =
            \begin{bmatrix}
                c_1    & c_2    & c_3    & \cdots  & \cdots  & r_1 \\
                c_2    & c_3    &        &         &         & \vdots \\
                c_3    &        &        &         &         & \vdots \\
                \vdots &        &        &         &         & r_{n-2} \\
                \vdots &        &        &         & r_{n-2} & r_{n-1} \\
                c_m    & \cdots & \cdots & r_{n-2} & r_{n-1} & r_n
            \end{bmatrix} \in \mathbb{C}^{np \times km},

    where :math:`c\in\mathbb{C}^{s\times p\times m}` and :math:`r\in\mathbb{C}^{k\times p\times m}`
    denote the first (matrix-valued) column and last (matrix-valued) row of the (block) Hankel
    matrix, respectively. The matrix :math:`H` as seen above is not explicitly constructed, only the
    arrays `c` and `r` are stored. Efficient matrix-vector multiplications are realized with DFT in
    the class' `apply` method (see :cite:`MSKC21` Algorithm 3.1. for details).

    Parameters
    ----------
    c
        The |NumPy array| of shape `(n)` or `(n, p, m)` that defines the first column of the
        (block) Hankel matrix.
    r
        The |NumPy array| of shape `(k,)` or `(k, p, m)` that defines the last row of the (block)
        Hankel matrix. If supplied, its first entry `r[0]` has to be equal to `c[-1]`.
        Defaults to `None`. If `r` is `None`, the behavior of :func:`scipy.linalg.hankel` is
        mimicked which sets `r` to zero (except for the first entry).
    name
        Name of the operator.
    """

    source: NumpyVectorSpace
    range: NumpyVectorSpace

    linear = True

    def __init__(self, c: np.ndarray, r: np.ndarray | None = None, solver: Solver | None = None,
                 name: str | None = None):
        assert isinstance(c, np.ndarray)
        c = c.reshape(-1, 1, 1) if c.ndim == 1 else c
        assert c.ndim == 3
        if r is None:
            r = np.zeros_like(c)
            r[0] = c[-1]
        else:
            assert isinstance(r, np.ndarray)
            r = r.reshape(-1, 1, 1) if r.ndim == 1 else r
            assert r.ndim == 3
            assert c.shape[1:] == r.shape[1:]
            assert np.allclose(r[0], c[-1])
        c.setflags(write=False)
        r.setflags(write=False)

        self.c = c
        self.r = r
        self.solver = solver
        self.name = name

        k, l = c.shape[0], r.shape[0]
        n = k + l - 1
        # zero pad to even length if real to avoid slow irfft
        z = int(np.isrealobj(c) and np.isrealobj(r) and n % 2)
        h = np.concatenate((c, r[1:], np.zeros([z, *c.shape[1:]])))
        shift = n // 2 + int(np.ceil((k - l) / 2)) + (n % 2) + z # this works
        self._circulant = NumpyCirculantOperator(np.roll(h, shift, axis=0))
        p, m = self._circulant._arr.shape[1:]
        self.source = NumpyVectorSpace(l*m)
        self.range = NumpyVectorSpace(k*p)

    def apply(self, U: NumpyVectorArray, mu: Mu | None = None) -> NumpyVectorArray:
        del mu  # unused
        assert U in self.source
        u = U.to_numpy()
        n, p, m = self._circulant._arr.shape
        x = np.zeros((n*m, u.shape[1]), dtype=u.dtype, order='F')
        for j in range(m):
            x[:self.source.dim][j::m] = np.flip(u[j::m], axis=0)
        return self.range.make_array(self._circulant._circular_matvec(x, self.range.dim))

    def apply_adjoint(self, V: NumpyVectorArray, mu: Mu | None = None) -> NumpyVectorArray:
        del mu  # unused
        assert V in self.range
        # H = R C J with block reversal and zero padding J and restriction R,
        # hence H^H = J^H C^H R^H, where J^H restricts and reverses the blocks
        n, p, m = self._circulant._arr.shape
        v = V.to_numpy()
        y = np.zeros((n*p, v.shape[1]), dtype=v.dtype, order='F')
        y[:self.range.dim] = v
        x = self._circulant._circular_matvec(y, self.source.dim, adjoint=True)
        u = np.empty_like(x)
        for j in range(m):
            u[j::m] = np.flip(x[j::m], axis=0)
        return self.source.make_array(u)

    @property
    def H(self) -> 'NumpyHankelOperator':
        h = np.concatenate([self.c, self.r[1:]], axis=0).conj().transpose(0, 2, 1)
        return self.with_(c=h[:self.r.shape[0]], r=h[self.r.shape[0]-1:],
                          solver=self._adjoint_solver)
