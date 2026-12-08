# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Base classes for |Operators| acting on |ListVectorArrays|."""

from typing import Any

from pymor.core.base import abstractmethod
from pymor.core.typing import NumpyMatrix
from pymor.operators.interface import Operator
from pymor.operators.numpy import NumpyMatrixOperator
from pymor.parameters.base import Mu
from pymor.solvers.interface import Solver
from pymor.vectorarrays.list import ListVectorArray, ListVectorSpace, NumpyListVectorSpace


class ListVectorArrayOperatorBase(Operator[ListVectorArray, ListVectorArray]):
    """Base |Operator| for |ListVectorArrays|."""

    source: ListVectorSpace[Any]
    range: ListVectorSpace[Any]

    @abstractmethod
    def _apply_one_vector(self, u, mu: Mu | None = None) -> Any:
        pass

    def _apply_adjoint_one_vector(self, v, mu: Mu | None = None):
        raise NotImplementedError

    def apply(self, U: ListVectorArray, mu: Mu | None = None) -> ListVectorArray:
        assert U in self.source
        V = [self._apply_one_vector(u, mu=mu) for u in U.vectors]
        return self.range.make_array(V)

    def apply_adjoint(self, V: ListVectorArray, mu: Mu | None = None) -> ListVectorArray:
        assert V in self.range
        try:
            U = [self._apply_adjoint_one_vector(v, mu=mu) for v in V.vectors]
        except NotImplementedError:
            return super().apply_adjoint(V, mu=mu)
        return self.source.make_array(U)


class LinearComplexifiedListVectorArrayOperatorBase(ListVectorArrayOperatorBase):
    """Base |Operator| for complexified |ListVectorArrays|."""

    linear = True

    @abstractmethod
    def _real_apply_one_vector(self, u, mu: Mu | None = None) -> Any:
        pass

    def _real_apply_adjoint_one_vector(self, v, mu: Mu | None = None):
        raise NotImplementedError

    def _apply_one_vector(self, u, mu: Mu | None = None):
        real_part = self._real_apply_one_vector(u.real_part, mu=mu)
        if u.imag_part is not None:
            imag_part = self._real_apply_one_vector(u.imag_part, mu=mu)
        else:
            imag_part = None
        return self.range.vector_type(real_part, imag_part)

    def _apply_adjoint_one_vector(self, v, mu: Mu | None = None):
        real_part = self._real_apply_adjoint_one_vector(v.real_part, mu=mu)
        if v.imag_part is not None:
            imag_part = self._real_apply_adjoint_one_vector(v.imag_part, mu=mu)
        else:
            imag_part = None
        return self.source.vector_type(real_part, imag_part)


# This class reuses the implementation of NumpyMatrixOperator with list-based spaces. Type checkers
# cannot express this, as the two base classes parametrize Operator with different array types.
# pyrefly: ignore[invalid-inheritance, inconsistent-inheritance]
class NumpyListVectorArrayMatrixOperator(ListVectorArrayOperatorBase, NumpyMatrixOperator):  # type: ignore[misc]
    """Variant of |NumpyMatrixOperator| using |ListVectorArray| instead of |NumpyVectorArray|.

    This class is mainly intended for performance tests of |ListVectorArray|.
    In general |NumpyMatrixOperator| should be used instead of this class.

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

    def __init__(self, matrix: NumpyMatrix, solver: Solver | None = None, name: str | None = None):
        super().__init__(matrix, solver=solver, name=name)
        self.source = NumpyListVectorSpace(matrix.shape[1])  # pyrefly: ignore[bad-override, bad-assignment]
        self.range = NumpyListVectorSpace(matrix.shape[0])  # pyrefly: ignore[bad-override, bad-assignment]

    def _apply_one_vector(self, u, mu: Mu | None = None):
        del mu  # unused
        return self.matrix.dot(u._array)

    def _apply_adjoint_one_vector(self, v, mu: Mu | None = None):
        raise NotImplementedError

    def _assemble_lincomb(self, operators, coefficients, identity_shift=0., name=None):  # pyrefly: ignore[bad-override]
        lincomb = super()._assemble_lincomb(operators, coefficients, identity_shift=identity_shift, name=name)
        if lincomb is None:
            return None
        else:
            return lincomb.with_(new_type=NumpyListVectorArrayMatrixOperator)
