# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Constructions of new |Operators| from existing ones, |IdentityOperator|, etc."""

from collections.abc import Sequence
from functools import reduce
from numbers import Number
from typing import Any, cast

import numpy as np
import scipy.linalg as spla

from pymor.core.defaults import defaults
from pymor.core.exceptions import InversionError
from pymor.core.typing import Complex, Integer, Real
from pymor.operators.interface import Operator
from pymor.parameters.base import Mu, ParametricObject
from pymor.parameters.functionals import (
    ParameterFunctional,
    ProjectionParameterFunctional,
)
from pymor.solvers.interface import Solver
from pymor.vectorarrays.interface import VectorArray, VectorSpace
from pymor.vectorarrays.numpy import NumpyVectorArray, NumpyVectorSpace


class LincombOperator[R: VectorArray, S: VectorArray](Operator[R, S]):
    """Linear combination of arbitrary |Operators|.

    This |Operator| represents a (possibly |Parameter| dependent)
    linear combination of a given list of |Operators|.

    Parameters
    ----------
    operators
        List of |Operators| whose linear combination is formed.
    coefficients
        A list of linear coefficients. A linear coefficient can
        either be a fixed number or a |ParameterFunctional|.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    def __init__(self, operators: Sequence[Operator[R, S]], coefficients: Sequence[Complex | ParameterFunctional],
                 solver: Solver | None = None, name: str | None = None):
        assert len(operators) > 0
        assert len(operators) == len(coefficients)
        assert all(isinstance(op, Operator) for op in operators)
        assert all(isinstance(c, ParameterFunctional | Number) for c in coefficients)
        assert all(op.source == operators[0].source for op in operators[1:])
        assert all(op.range == operators[0].range for op in operators[1:])
        operators = tuple(operators)
        coefficients = tuple(coefficients)

        self.operators = operators
        self.coefficients = coefficients
        self.solver = solver
        self.name = name

        self.source = operators[0].source
        self.range = operators[0].range
        self.linear = all(op.linear for op in operators)

    @property
    def H(self) -> 'LincombOperator[S, R]':
        return cast('LincombOperator[S, R]',  # with_ cannot express the swapped type parameters
                    self.with_(operators=[op.H for op in self.operators],
                               coefficients=[c.conjugate() for c in self.coefficients],
                               solver=self._adjoint_solver))

    def evaluate_coefficients(self, mu: Mu | None) -> list[Complex]:
        """Compute the linear coefficients for given |parameter values|.

        Parameters
        ----------
        mu
            |Parameter values| for which to compute the linear coefficients.

        Returns
        -------
        coefficients
            List of linear coefficients.
        """
        assert self.parameters.assert_compatible(mu)
        return [c.evaluate(mu) if isinstance(c, ParameterFunctional) else c for c in self.coefficients]

    def apply(self, U: S, mu: Mu | None = None) -> R:
        coeffs = self.evaluate_coefficients(mu)
        if coeffs[0]:
            R = self.operators[0].apply(U, mu=mu)
            R.scal(coeffs[0])
        else:
            R = self.range.zeros(len(U))
        for op, c in zip(self.operators[1:], coeffs[1:], strict=True):
            if c:
                R.axpy(c, op.apply(U, mu=mu))
        return R

    def apply2(self, V: R, U: S, mu: Mu | None = None) -> np.ndarray:
        coeffs = self.evaluate_coefficients(mu)
        coeffs_and_matrices = [(c, self.operators[i].apply2(V, U, mu=mu))
                               for i, c in enumerate(coeffs) if c]
        if not coeffs_and_matrices:
            return np.zeros((len(V), len(U)))
        else:
            coeffs, matrices = zip(*coeffs_and_matrices, strict=True)
        coeffs_dtype = reduce(np.promote_types, (np.dtype(type(c)) for c in coeffs))
        matrices_dtype = reduce(np.promote_types, (m.dtype for m in matrices))
        common_dtype = np.promote_types(coeffs_dtype, matrices_dtype)
        R = (coeffs[0] * matrices[0]).astype(common_dtype, copy=False)
        for m, c in zip(matrices[1:], coeffs[1:], strict=True):
            R += c * m
        return R

    def pairwise_apply2(self, V: R, U: S, mu: Mu | None = None) -> np.ndarray:
        coeffs = self.evaluate_coefficients(mu)
        coeffs_and_matrices = [(c, self.operators[i].pairwise_apply2(V, U, mu=mu))
                               for i, c in enumerate(coeffs) if c]
        if not coeffs_and_matrices:
            return np.zeros((len(V), len(U)))
        else:
            coeffs, matrices = zip(*coeffs_and_matrices, strict=True)
        coeffs_dtype = reduce(np.promote_types, (np.dtype(type(c)) for c in coeffs))
        matrices_dtype = reduce(np.promote_types, (m.dtype for m in matrices))
        common_dtype = np.promote_types(coeffs_dtype, matrices_dtype)
        R = (coeffs[0] * matrices[0]).astype(common_dtype, copy=False)
        for m, c in zip(matrices[1:], coeffs[1:], strict=True):
            R += c * m
        return R

    def apply_adjoint(self, V: R, mu: Mu | None = None) -> S:
        coeffs = self.evaluate_coefficients(mu)
        if coeffs[0]:
            R = self.operators[0].apply_adjoint(V, mu=mu)
            R.scal(np.conj(coeffs[0]))
        else:
            R = self.source.zeros(len(V))
        for op, c in zip(self.operators[1:], coeffs[1:], strict=True):
            if c:
                R.axpy(np.conj(c), op.apply_adjoint(V, mu=mu))
        return R

    def assemble(self, mu: Mu | None = None) -> 'Operator[R, S]':
        from pymor.algorithms.lincomb import assemble_lincomb
        operators = tuple(op.assemble(mu) for op in self.operators)
        coefficients = self.evaluate_coefficients(mu)
        # try to form a linear combination
        op = assemble_lincomb(operators, coefficients, solver=self.solver, name=self.name)
        # To avoid infinite recursions, only use the result if at least one of the following
        # is true:
        #   - The operator is parametric, so the the result of assemble *must* be a different,
        #     non-parametric operator.
        #   - One of self.operators changed by calling 'assemble' on it.
        #   - The result of assemble_lincomb is of a different type than the original operator.
        #   - assemble_lincomb could simplify the list of assembled operators,
        #     which we define to be the case when the number of operators has ben reduced.
        if (self.parametric
                or operators != self.operators  # for this comparison to work self.operators always has to be a tuple!
                or type(op) is not type(self)
                or len(op.operators) < len(operators)):
            return op
        else:
            return self

    def jacobian(self, U: S, mu: Mu | None = None) -> 'Operator[R, S]':
        if self.linear:
            return self.assemble(mu)
        jacobians = [op.jacobian(U, mu) for op in self.operators]
        return LincombOperator(jacobians, self.coefficients,
                               solver=self._jacobian_solver).assemble(mu)

    def d_mu(self, parameter: str, index: Integer = 0) -> 'LincombOperator[R, S]':
        for op in self.operators:
            if parameter in op.parameters:
                raise NotImplementedError
        derivative_coefficients: list[Complex | ParameterFunctional] = []
        for coef in self.coefficients:
            if isinstance(coef, ParametricObject):
                derivative_coefficients.append(coef.d_mu(parameter, index))
            else:
                derivative_coefficients.append(0.)
        return self.with_(coefficients=derivative_coefficients, solver=self.solver)

    def _apply_inverse(self, V: R, mu: Mu | None, initial_guess: S | None) -> tuple[S, dict[str, Any]]:
        if len(self.operators) != 1:
            raise NotImplementedError
        U = self.operators[0].apply_inverse(V, mu=mu, initial_guess=initial_guess)
        coeff = self.evaluate_coefficients(mu)[0]
        if coeff == 0.:
            raise InversionError
        U *= (1. / coeff)
        return U, {}

    def _apply_inverse_adjoint(self, U: S, mu: Mu | None, initial_guess: R | None) -> tuple[R, dict[str, Any]]:
        if len(self.operators) != 1:
            raise NotImplementedError
        V = self.operators[0].apply_inverse_adjoint(U, mu=mu, initial_guess=initial_guess)
        coeff = self.evaluate_coefficients(mu)[0]
        if coeff == 0.:
            raise InversionError
        V *= (1. / coeff)
        return V, {}

    def _as_array(self, source: bool, mu: Mu | None) -> Any:
        coefficients = np.array(self.evaluate_coefficients(mu))
        arrays = [op.as_source_array(mu) if source else op.as_range_array(mu) for op in self.operators]
        R = arrays[0]
        R.scal(coefficients[0])
        for c, v in zip(coefficients[1:], arrays[1:], strict=True):
            R.axpy(c, v)
        return R

    def as_range_array(self, mu: Mu | None = None) -> R:
        return self._as_array(False, mu)

    def as_source_array(self, mu: Mu | None = None) -> S:
        return self._as_array(True, mu)


class ConcatenationOperator[R: VectorArray, S: VectorArray](Operator[R, S]):
    """|Operator| representing the concatenation of two |Operators|.

    Parameters
    ----------
    operators
        Tuple  of |Operators| to concatenate. `operators[-1]`
        is the first applied operator, `operators[0]` is the last
        applied operator.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    def __init__(self, operators: Sequence[Operator], solver: Solver | None = None, name: str | None = None):
        assert all(isinstance(op, Operator) for op in operators)
        assert all(operators[i].source == operators[i+1].range for i in range(len(operators)-1))
        operators = tuple(operators)

        self.operators = operators
        self.solver = solver
        self.name = name

        self.source = operators[-1].source
        self.range = operators[0].range
        self.linear = all(op.linear for op in operators)

    @property
    def H(self) -> 'ConcatenationOperator[S, R]':
        cls: type[ConcatenationOperator] = type(self)  # type arguments are inferred from the arguments
        return cls(tuple(op.H for op in self.operators[::-1]), solver=self._adjoint_solver)

    def apply(self, U: S, mu: Mu | None = None) -> R:
        assert self.parameters.assert_compatible(mu)
        for op in self.operators[::-1]:
            U = op.apply(U, mu=mu)
        return cast(R, U)  # the intermediate types are not tracked

    def apply_adjoint(self, V: R, mu: Mu | None = None) -> S:
        assert self.parameters.assert_compatible(mu)
        for op in self.operators:
            V = op.apply_adjoint(V, mu=mu)
        return cast(S, V)  # the intermediate types are not tracked

    def jacobian(self, U: S, mu: Mu | None = None) -> 'ConcatenationOperator[R, S]':
        assert len(U) == 1
        Us = [U]
        for op in self.operators[:0:-1]:
            Us.append(op.apply(Us[-1], mu=mu))
        return ConcatenationOperator(tuple(op.jacobian(U, mu=mu)
                                           for op, U in zip(self.operators, Us[::-1], strict=True)),
                                     solver=self._jacobian_solver)

    def d_mu(self, parameter: str, index: Integer = 0) -> 'LincombOperator[R, S]':
        summands: list[Operator[R, S]] = []
        for i, op in enumerate(self.operators):
            op_d_mu = op.d_mu(parameter, index)
            if isinstance(op_d_mu, ZeroOperator):
                continue
            if not all(o.linear for o in self.operators[:i]):
                raise NotImplementedError
            ops = list(self.operators)
            ops[i] = op_d_mu
            summands.append(ConcatenationOperator(ops))
        return LincombOperator(summands, [1.] * len(summands), solver=self.solver)

    def restricted(self, dofs: np.ndarray) -> tuple['ConcatenationOperator[NumpyVectorArray, NumpyVectorArray]',
                                                    np.ndarray]:
        restricted_ops = []
        for op in self.operators:
            rop, dofs = op.restricted(dofs)
            restricted_ops.append(rop)
        return ConcatenationOperator(restricted_ops), dofs

    def __matmul__[S2: VectorArray](self, other: Operator[S, S2]) -> 'ConcatenationOperator[R, S2]':
        if not isinstance(other, Operator):
            return NotImplemented

        if self.name is not None:
            if isinstance(other, ConcatenationOperator) and other.name is None:
                operators = (self,) + other.operators
            else:
                operators = (self, other)
        elif isinstance(other, ConcatenationOperator) and other.name is None:
            operators = self.operators + other.operators
        else:
            operators = self.operators + (other,)

        return ConcatenationOperator(operators)

    def __rmatmul__[R2: VectorArray](self, other: Operator[R2, R]) -> 'Operator[R2, S]':
        if not isinstance(other, Operator):
            return NotImplemented

        # note that 'other' can never be a ConcatenationOperator
        if self.name is not None:
            operators = (other, self)
        else:
            operators = (other,) + self.operators

        return ConcatenationOperator(operators)


class ProjectedOperator(Operator):
    """Generic |Operator| representing the projection of an |Operator| to a subspace.

    This operator is implemented as the concatenation of the linear combination with
    `source_basis`, application of the original `operator` and projection onto
    `range_basis`. As such, this operator can be used to obtain a reduced basis
    projection of any given |Operator|. However, no offline/online decomposition is
    performed, so this operator is mainly useful for testing before implementing
    offline/online decomposition for a specific application.

    This operator is instantiated in :func:`pymor.algorithms.projection.project`
    as a default implementation for parametric or nonlinear operators.

    Parameters
    ----------
    operator
        The |Operator| to project.
    range_basis
        See :func:`pymor.algorithms.projection.project`.
    source_basis
        See :func:`pymor.algorithms.projection.project`.
    product
        See :func:`pymor.algorithms.projection.project`.
    solver
        The |solver| for the projected operator.
    """

    linear = False

    def __init__(self, operator: Operator, range_basis: VectorArray | None, source_basis: VectorArray | None,
                 product: Operator | None = None, solver: Solver | None = None, name: str | None = None):
        assert isinstance(operator, Operator)
        assert source_basis is None or source_basis in operator.source
        assert range_basis is None or range_basis in operator.range
        assert (product is None
                or (isinstance(product, Operator)
                    and range_basis is not None
                    and operator.range == product.source
                    and product.range == product.source))
        if source_basis is not None:
            source_basis = source_basis.copy()
        if range_basis is not None:
            range_basis = range_basis.copy()

        self.operator = operator
        self.range_basis = range_basis
        self.source_basis = source_basis
        self.product = product
        self.solver = solver
        self.name = name

        self.source = NumpyVectorSpace(len(source_basis)) if source_basis is not None else operator.source
        self.range = NumpyVectorSpace(len(range_basis)) if range_basis is not None else operator.range
        self.linear = operator.linear

    @property
    def H(self) -> 'Operator[VectorArray, VectorArray]':
        if self.product:
            return super().H
        else:
            return ProjectedOperator(self.operator.H, self.source_basis, self.range_basis,
                                     solver=self._adjoint_solver)

    def apply(self, U: VectorArray, mu: Mu | None = None) -> VectorArray:
        assert self.parameters.assert_compatible(mu)
        if self.source_basis is None:
            if self.range_basis is None:
                return self.operator.apply(U, mu=mu)
            elif self.product is None:
                return self.range.make_array(self.operator.apply2(self.range_basis, U, mu=mu))
            else:
                V = self.operator.apply(U, mu=mu)
                return self.range.make_array(self.product.apply2(self.range_basis, V))
        else:
            UU = self.source_basis.lincomb(U.to_numpy())
            if self.range_basis is None:
                return self.operator.apply(UU, mu=mu)
            elif self.product is None:
                return self.range.make_array(self.operator.apply2(self.range_basis, UU, mu=mu))
            else:
                V = self.operator.apply(UU, mu=mu)
                return self.range.make_array(self.product.apply2(self.range_basis, V))

    def jacobian(self, U: VectorArray, mu: Mu | None = None) -> 'Operator[VectorArray, VectorArray]':
        assert len(U) == 1
        assert self.parameters.assert_compatible(mu)
        if self.linear:
            return self.assemble(mu)
        if self.source_basis is None:
            J = self.operator.jacobian(U, mu=mu)
        else:
            J = self.operator.jacobian(self.source_basis.lincomb(U.to_numpy()), mu=mu)
        from pymor.algorithms.projection import project
        pop = project(J, range_basis=self.range_basis, source_basis=self.source_basis,
                      product=self.product)
        if jac_solver := self._jacobian_solver:
            pop = pop.with_(solver=jac_solver)
        return pop

    def assemble(self, mu: Mu | None = None) -> 'Operator[VectorArray, VectorArray]':
        op = self.operator.assemble(mu=mu)
        if op == self.operator:  # avoid infinite recursion in apply_inverse default impl
            return self
        from pymor.algorithms.projection import project
        pop = project(op, range_basis=self.range_basis, source_basis=self.source_basis,
                      product=self.product)
        if solver := self.solver:
            pop = pop.with_(solver=solver)
        return pop

    def apply_adjoint(self, V: VectorArray, mu: Mu | None = None) -> VectorArray:
        assert V in self.range
        if self.range_basis is not None:
            V = self.range_basis.lincomb(V.to_numpy())
        U = self.operator.apply_adjoint(V, mu)
        if self.source_basis is not None:
            U = self.source.make_array(self.source_basis.inner(U))
        return U


class LowRankOperator[R: VectorArray, S: VectorArray](Operator[R, S]):
    """Non-parametric low-rank operator.

    Represents an operator of the form :math:`L C R^H` or
    :math:`L C^{-1} R^H` where :math:`L` and :math:`R` are
    |VectorArrays| of column vectors and :math:`C` a 2D |NumPy array|.

    Parameters
    ----------
    left
        |VectorArray| representing :math:`L`.
    core
        |NumPy array| representing :math:`C`.
    right
        |VectorArray| representing :math:`R`.
    inverted
        Whether :math:`C` is inverted.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    linear = True

    def __init__(self, left: R, core: np.ndarray, right: S, inverted: bool = False, solver: Solver | None = None,
                 name: str | None = None):
        assert isinstance(left, VectorArray)
        assert isinstance(right, VectorArray)
        assert len(left) == len(right)
        assert isinstance(core, np.ndarray)
        assert core.ndim == 2
        assert core.shape[0] == core.shape[1] == len(left)

        self.left = left
        self.core = core
        self.right = right
        self.inverted = inverted
        self.solver = solver
        self.name = name

        self.source = right.space
        self.range = left.space

    @property
    def H(self) -> 'LowRankOperator[S, R]':
        cls: type[LowRankOperator] = type(self)  # type arguments are inferred from the arguments
        return cls(self.right,
                          self.core.T.conj(),
                          self.left,
                          inverted=self.inverted,
                          solver=self._adjoint_solver)

    def apply(self, U: S, mu: Mu | None = None) -> R:
        del mu  # unused
        assert U in self.source
        V = self.right.inner(U)
        if self.inverted:
            V = spla.solve(self.core, V)
        else:
            V = self.core @ V
        return self.left.lincomb(V)

    def apply_adjoint(self, V: R, mu: Mu | None = None) -> S:
        del mu  # unused
        assert V in self.range
        U = self.left.inner(V)
        if self.inverted:
            U = spla.solve(self.core.T.conj(), U)
        else:
            U = self.core.T.conj() @ U
        return self.right.lincomb(U)


class LowRankUpdatedOperator[R: VectorArray, S: VectorArray](LincombOperator[R, S]):
    r"""|Operator| plus :class:`LowRankOperator`.

    Represents a linear combination of an |Operator| and
    :class:`LowRankOperator`. Uses the Sherman-Morrison-Woodbury formula
    in `apply_inverse` and `apply_inverse_adjoint`:

    .. math::
        \left(\alpha A + \beta L C R^H \right)^{-1}
        & = \alpha^{-1} A^{-1}
            - \alpha^{-1} \beta A^{-1} L C
            \left(\alpha C + \beta C R^H A^{-1} L C \right)^{-1}
            C R^H A^{-1}, \\
        \left(\alpha A + \beta L C^{-1} R^H \right)^{-1}
        & = \alpha^{-1} A^{-1}
            - \alpha^{-1} \beta A^{-1} L
            \left(\alpha C + \beta R^H A^{-1} L \right)^{-1}
            R^H A^{-1}.

    Parameters
    ----------
    operator
        |Operator|.
    lr_operator
        :class:`LowRankOperator`.
    coeff
        A linear coefficient for `operator`. Can either be a fixed
        number or a |ParameterFunctional|.
    lr_coeff
        A linear coefficient for `lr_operator`. Can either be a fixed
        number or a |ParameterFunctional|.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    def __init__(self, operator: Operator[R, S], lr_operator: LowRankOperator[R, S],
                 coeff: Complex | ParameterFunctional, lr_coeff: Complex | ParameterFunctional,
                 solver: Solver | None = None, name: str | None = None):
        assert isinstance(lr_operator, LowRankOperator)
        super().__init__([operator, lr_operator], [coeff, lr_coeff],
                         solver=solver, name=name)
        self.operator = operator
        self.lr_operator = lr_operator
        self.coeff = coeff
        self.lr_coeff = lr_coeff

    def _apply_inverse(self, V: R, mu: Mu | None, initial_guess: S | None) -> tuple[S, dict[str, Any]]:
        del initial_guess  # unused
        A, LR = self.operator, self.lr_operator
        L, C, R = LR.left, LR.core, LR.right
        if not LR.inverted:
            L = L.lincomb(C)
            R = R.lincomb(C.conj().T)
        alpha, beta = self.evaluate_coefficients(mu)
        AinvV = A.apply_inverse(V)
        AinvL = A.apply_inverse(L)
        mat = alpha * C + beta * R.inner(AinvL)
        RhAinvV = R.inner(AinvV)
        U = AinvV
        U.axpy(-beta, AinvL.lincomb(spla.solve(mat, RhAinvV)))
        U.scal(1 / alpha)
        return U, {}

    def _apply_inverse_adjoint(self, U: S, mu: Mu | None, initial_guess: R | None) -> tuple[R, dict[str, Any]]:
        del initial_guess  # unused
        A, LR = self.operator, self.lr_operator
        L, C, R = LR.left, LR.core, LR.right
        if not LR.inverted:
            L = L.lincomb(C)
            R = R.lincomb(C.conj().T)
        alpha, beta = (c.conjugate() for c in self.evaluate_coefficients(mu))
        AinvhU = A.apply_inverse_adjoint(U)
        AinvhR = A.apply_inverse_adjoint(R)
        mat = alpha * C.T.conj() + beta * L.inner(AinvhR)
        LhAinvhU = L.inner(AinvhU)
        V = AinvhU
        V.axpy(-beta, AinvhR.lincomb(spla.solve(mat, LhAinvhU)))
        V.scal(1 / alpha)
        return V, {}


class ComponentProjectionOperator[S: VectorArray](Operator[NumpyVectorArray, S]):
    """|Operator| representing the projection of a |VectorArray| onto some of its components.

    Parameters
    ----------
    components
        List or 1D |NumPy array| of the indices of the vector
        :meth:`~pymor.vectorarrays.interface.VectorArray.dofs` that are
        to be extracted by the operator.
    source
        Source |VectorSpace| of the operator.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    range: NumpyVectorSpace

    linear = True

    def __init__(self, components: Sequence[int] | np.ndarray, source: VectorSpace[S], solver: Solver | None = None,
                 name: str | None = None):
        assert all(0 <= c < source.dim for c in components)
        components = np.array(components, dtype=np.int32)

        self.components = components
        self.source = source
        self.solver = solver
        self.name = name

        self.range = NumpyVectorSpace(len(components))

    def apply(self, U: S, mu: Mu | None = None) -> NumpyVectorArray:
        del mu  # unused
        assert U in self.source
        return self.range.make_array(U.dofs(self.components))

    def restricted(self, dofs: np.ndarray) -> 'tuple[IdentityOperator[NumpyVectorArray], np.ndarray]':
        assert all(0 <= c < self.range.dim for c in dofs)
        source_dofs = self.components[dofs]
        return IdentityOperator(NumpyVectorSpace(len(source_dofs))), source_dofs


class IdentityOperator[A: VectorArray](Operator[A, A]):
    """The identity |Operator|.

    In other words::

        op.apply(U) == U

    Parameters
    ----------
    space
        The |VectorSpace| the operator acts on.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    linear = True

    def __init__(self, space: VectorSpace[A], solver: Solver | None = None, name: str | None = None):
        assert isinstance(space, VectorSpace)

        self.space = space
        self.solver = solver
        self.name = name

        self.source = self.range = space

    @property
    def H(self) -> 'IdentityOperator[A]':
        return self

    def apply(self, U: A, mu: Mu | None = None) -> A:
        del mu  # unused
        assert U in self.source
        return U.copy()

    def apply_adjoint(self, V: A, mu: Mu | None = None) -> A:
        del mu  # unused
        assert V in self.range
        return V.copy()

    def _apply_inverse(self, V: A, mu: Mu | None, initial_guess: A | None) -> tuple[A, dict[str, Any]]:
        del mu, initial_guess  # unused
        return V.copy(), {}

    def _apply_inverse_adjoint(self, U: A, mu: Mu | None, initial_guess: A | None) -> tuple[A, dict[str, Any]]:
        del mu, initial_guess  # unused
        return U.copy(), {}

    def assemble(self, mu: Mu | None = None) -> 'IdentityOperator[A]':
        del mu  # unused
        return self

    def restricted(self, dofs: np.ndarray) -> 'tuple[IdentityOperator[NumpyVectorArray], np.ndarray]':
        assert all(0 <= c < self.range.dim for c in dofs)
        return IdentityOperator(NumpyVectorSpace(len(dofs))), dofs


class ConstantOperator[R: VectorArray, S: VectorArray](Operator[R, S]):
    """A constant |Operator| always returning the same vector.

    Parameters
    ----------
    value
        A |VectorArray| of length 1 containing the vector which is
        returned by the operator.
    source
        Source |VectorSpace| of the operator.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    linear = False

    def __init__(self, value: R, source: VectorSpace[S], solver: Solver | None = None, name: str | None = None):
        assert isinstance(value, VectorArray)
        assert isinstance(source, VectorSpace)
        assert len(value) == 1
        value = value.copy()

        self.value = value
        self.source = source
        self.solver = solver
        self.name = name

        self.range = value.space

    def apply(self, U: S, mu: Mu | None = None) -> R:
        del mu  # unused
        assert U in self.source
        return self.value[[0] * len(U)].copy()

    def jacobian(self, U: S, mu: Mu | None = None) -> 'ZeroOperator[R, S]':
        del mu  # unused
        assert U in self.source
        assert len(U) == 1
        return ZeroOperator(self.range, self.source, solver=self._jacobian_solver)

    def restricted(self, dofs: np.ndarray) -> 'tuple[ConstantOperator[NumpyVectorArray, NumpyVectorArray], np.ndarray]':
        assert all(0 <= c < self.range.dim for c in dofs)
        restricted_value = NumpyVectorSpace.make_array(self.value.dofs(dofs))
        return ConstantOperator(restricted_value, NumpyVectorSpace(len(dofs))), dofs


class ZeroOperator[R: VectorArray, S: VectorArray](Operator[R, S]):
    """The |Operator| which maps every vector to zero.

    Parameters
    ----------
    range
        Range |VectorSpace| of the operator.
    source
        Source |VectorSpace| of the operator.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    linear = True

    def __init__(self, range: VectorSpace[R], source: VectorSpace[S], solver: Solver | None = None,
                 name: str | None = None):
        assert isinstance(range, VectorSpace)
        assert isinstance(source, VectorSpace)

        self.range = range
        self.source = source
        self.solver = solver
        self.name = name

    @property
    def H(self) -> 'ZeroOperator[S, R]':
        cls: type[ZeroOperator] = type(self)  # type arguments are inferred from the arguments
        return cls(self.source, self.range, solver=self._adjoint_solver)

    def apply(self, U: S, mu: Mu | None = None) -> R:
        del mu  # unused
        assert U in self.source
        return self.range.zeros(len(U))

    def apply_adjoint(self, V: R, mu: Mu | None = None) -> S:
        del mu  # unused
        assert V in self.range
        return self.source.zeros(len(V))

    def restricted(self, dofs: np.ndarray) -> 'tuple[ZeroOperator[NumpyVectorArray, NumpyVectorArray], np.ndarray]':
        assert all(0 <= c < self.range.dim for c in dofs)
        return ZeroOperator(NumpyVectorSpace(len(dofs)), NumpyVectorSpace(0)), np.array([], dtype=np.int32)


class VectorArrayOperator(Operator):
    """Wraps a |VectorArray| as an |Operator|.

    If `adjoint` is `False`, the operator maps from `NumpyVectorSpace(len(array))`
    to `array.space` by forming linear combinations of the vectors in the array
    with given coefficient arrays.

    If `adjoint == True`, the operator maps from `array.space` to
    `NumpyVectorSpace(len(array))` by forming the inner products of the argument
    with the vectors in the given array.

    Parameters
    ----------
    array
        The |VectorArray| which is to be treated as an operator.
    adjoint
        See description above.
    solver
        The |Solver| for the operator.
    name
        The name of the operator.
    """

    linear = True

    def __init__(self, array: VectorArray, adjoint: bool = False, solver: Solver | None = None,
                 name: str | None = None):
        array = array.copy()

        self.array = array
        self.adjoint = adjoint
        self.solver = solver
        self.name = name

        if adjoint:
            self.source = array.space
            self.range = NumpyVectorSpace(len(array))
        else:
            self.source = NumpyVectorSpace(len(array))
            self.range = array.space

    @property
    def H(self) -> 'VectorArrayOperator':
        return VectorArrayOperator(self.array, not self.adjoint, solver=self._adjoint_solver)

    def apply(self, U: VectorArray, mu: Mu | None = None) -> VectorArray:
        del mu  # unused
        assert U in self.source
        if not self.adjoint:
            return self.array.lincomb(U.to_numpy())
        else:
            return self.range.make_array(self.array.inner(U))

    def apply_adjoint(self, V: VectorArray, mu: Mu | None = None) -> VectorArray:
        del mu  # unused
        assert V in self.range
        if not self.adjoint:
            return self.source.make_array(self.array.inner(V))
        else:
            return self.array.lincomb(V.to_numpy())

    def as_range_array(self, mu: Mu | None = None) -> VectorArray:
        if not self.adjoint:
            return self.array.copy()
        else:
            return super().as_range_array(mu)

    def as_source_array(self, mu: Mu | None = None) -> VectorArray:
        if self.adjoint:
            return self.array.copy()
        else:
            return super().as_source_array(mu)

    def restricted(self, dofs: np.ndarray) -> 'tuple[VectorArrayOperator, np.ndarray]':
        assert all(0 <= c < self.range.dim for c in dofs)
        if not self.adjoint:
            restricted_value = NumpyVectorSpace.make_array(self.array.dofs(dofs))
            return VectorArrayOperator(restricted_value, False), np.arange(self.source.dim, dtype=np.int32)
        else:
            raise NotImplementedError


class VectorOperator(VectorArrayOperator):
    r"""Wrap a vector as a vector-like |Operator|.

    Given a vector :math:`v` of dimension :math:`d`, this class represents
    the operator

    .. math::

        \mathrm{op}\colon \mathbb{R}^1 &\to \mathbb{R}^d, \\
                       x &\mapsto x \cdot v.

    In particular::

        VectorOperator(vector).as_range_array() == vector

    Parameters
    ----------
    vector
        |VectorArray| of length 1 containing the vector :math:`v`.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    linear = True
    source = NumpyVectorSpace(1)

    def __init__(self, vector: VectorArray, solver: Solver | None = None, name: str | None = None):
        assert isinstance(vector, VectorArray)
        assert len(vector) == 1
        super().__init__(vector, adjoint=False, solver=solver, name=name)
        self.vector = self.array  # do not init with vector arg, as vector gets copied in VectorArrayOperator.__init__


class VectorFunctional(VectorArrayOperator):
    r"""Wrap a vector as a linear |Functional|.

    Given a vector :math:`v` of dimension :math:`d`, this class represents
    the functional

    .. math::

        f\colon \mathbb{R}^d &\to \mathbb{R}^1, \\
                   u &\mapsto (u, v),

    where :math:`(\cdot, \cdot)` denotes the inner product given by `product`.

    In particular, if `product` is `None` ::

        VectorFunctional(vector).as_source_array() == vector.

    If `product` is not none, we obtain ::

        VectorFunctional(vector).as_source_array() == product.apply(vector).

    Parameters
    ----------
    vector
        |VectorArray| of length 1 containing the vector :math:`v`.
    product
        |Operator| representing the scalar product to use.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    linear = True
    range = NumpyVectorSpace(1)

    def __init__(self, vector: VectorArray, product: Operator | None = None, solver: Solver | None = None,
                 name: str | None = None):
        assert isinstance(vector, VectorArray)
        assert len(vector) == 1
        assert product is None or isinstance(product, Operator) and vector in product.source
        if product is None:
            super().__init__(vector, adjoint=True, solver=solver, name=name)
        else:
            super().__init__(product.apply(vector), adjoint=True, solver=solver, name=name)
        self.vector = self.array  # do not init with vector arg, as vector gets copied in VectorArrayOperator.__init__
        self.product = product


class ProxyOperator[R: VectorArray, S: VectorArray](Operator[R, S]):
    """Forwards all interface calls to given |Operator|.

    Mainly useful as base class for other |Operator| implementations.

    Parameters
    ----------
    operator
        The |Operator| to wrap.
    solver
        The |Solver| for the operator.
    name
        Name of the wrapping operator.
    """

    def __init__(self, operator: Operator[R, S], solver: Solver | None = None, name: str | None = None):
        assert isinstance(operator, Operator)

        self.operator = operator
        self.solver = solver
        self.name = name

        self.source = operator.source
        self.range = operator.range
        self.linear = operator.linear

    @property
    def H(self) -> 'Operator[S, R]':
        # with_ cannot express the swapped type parameters
        return cast('Operator[S, R]', self.with_(operator=self.operator.H, solver=self._adjoint_solver))

    def apply(self, U: S, mu: Mu | None = None) -> R:
        return self.operator.apply(U, mu=mu)

    def apply_adjoint(self, V: R, mu: Mu | None = None) -> S:
        return self.operator.apply_adjoint(V, mu=mu)

    def _apply_inverse(self, V: R, mu: Mu | None, initial_guess: S | None) -> tuple[S, dict[str, Any]]:
        return self.operator.apply_inverse(V, mu=mu, initial_guess=initial_guess), {}

    def _apply_inverse_adjoint(self, U: S, mu: Mu | None, initial_guess: R | None) -> tuple[R, dict[str, Any]]:
        return self.operator.apply_inverse_adjoint(U, mu=mu, initial_guess=initial_guess), {}

    def jacobian(self, U: S, mu: Mu | None = None) -> 'Operator[R, S]':
        jac = self.operator.jacobian(U, mu=mu)
        if jac_solver := self._jacobian_solver:
            jac = jac.with_(solver=jac_solver)
        return jac

    def restricted(self, dofs: np.ndarray) -> 'tuple[Operator[NumpyVectorArray, NumpyVectorArray], np.ndarray]':
        op, source_dofs = self.operator.restricted(dofs)
        # with_ cannot express the changed type parameters
        restricted_op = cast('Operator[NumpyVectorArray, NumpyVectorArray]', self.with_(operator=op))
        return restricted_op, source_dofs


class FixedParameterOperator[R: VectorArray, S: VectorArray](ProxyOperator[R, S]):
    """Makes an |Operator| |Parameter|-independent by setting fixed |parameter values|.

    Parameters
    ----------
    operator
        The |Operator| to wrap.
    mu
        The fixed |parameter values| that will be fed to the
        :meth:`~pymor.operators.interface.Operator.apply` method
        (and related methods) of `operator`.
    """

    def __init__(self, operator: Operator[R, S], mu: Mu | None = None, solver: Solver | None = None,
                 name: str | None = None):
        super().__init__(operator, solver=solver, name=name)
        assert operator.parameters.assert_compatible(mu)
        self.mu = mu
        if mu:
            self.parameters_internal = operator.parameters

    def apply(self, U: S, mu: Mu | None = None) -> R:
        del mu  # unused
        return self.operator.apply(U, mu=self.mu)

    def apply_adjoint(self, V: R, mu: Mu | None = None) -> S:
        del mu  # unused
        return self.operator.apply_adjoint(V, mu=self.mu)

    def _apply_inverse(self, V: R, mu: Mu | None, initial_guess: S | None) -> tuple[S, dict[str, Any]]:
        del mu  # unused
        return self.operator.apply_inverse(V, mu=self.mu, initial_guess=initial_guess), {}

    def _apply_inverse_adjoint(self, U: S, mu: Mu | None, initial_guess: R | None) -> tuple[R, dict[str, Any]]:
        del mu  # unused
        return self.operator.apply_inverse_adjoint(U, mu=self.mu, initial_guess=initial_guess), {}

    def jacobian(self, U: S, mu: Mu | None = None) -> 'Operator[R, S]':
        del mu  # unused
        jac = self.operator.jacobian(U, mu=self.mu)
        if jac_solver := self._jacobian_solver:
            jac = jac.with_(solver=jac_solver)
        return jac


class LinearOperator[R: VectorArray, S: VectorArray](ProxyOperator[R, S]):
    """Mark the wrapped |Operator| to be linear."""

    def __init__(self, operator: Operator[R, S], solver: Solver | None = None, name: str | None = None):
        super().__init__(operator, solver=solver, name=name)
        self.linear = True


class AffineOperator[R: VectorArray, S: VectorArray](ProxyOperator[R, S]):
    """Decompose an affine |Operator| into affine_shift and linear_part."""

    def __init__(self, operator: Operator[R, S], solver: Solver | None = None, name: str | None = None):
        if operator.parametric:
            raise NotImplementedError
        super().__init__(operator, solver=solver, name=name)
        self.affine_shift = ConstantOperator(operator.apply(operator.source.zeros()), source=operator.source)
        self.linear_part = LinearOperator(operator - self.affine_shift)

    def jacobian(self, U: S, mu: Mu | None = None) -> 'Operator[R, S]':
        jac = self.linear_part.jacobian(U, mu)
        if jac_solver := self._jacobian_solver:
            jac = jac.with_(solver=jac_solver)
        return jac


class InverseOperator[R: VectorArray, S: VectorArray](Operator[R, S]):
    """Represents the inverse of a given |Operator|.

    Parameters
    ----------
    operator
        The |Operator| of which the inverse is formed.
    solver
        The |Solver| for the operator. Note that setting `solver`
        here will not override the solver for the wrapped operator.
        Rather it will replace its implementation of `apply`.
    name
        If not `None`, name of the operator.
    """

    def __init__(self, operator: Operator[S, R], solver: Solver | None = None, name: str | None = None):
        assert isinstance(operator, Operator)

        self.operator = operator
        self.solver = solver
        self.name = name

        self.source = operator.range
        self.range = operator.source
        self.linear = operator.linear

    @property
    def H(self) -> 'InverseAdjointOperator[S, R]':
        return InverseAdjointOperator(self.operator, solver=self._adjoint_solver)

    def apply(self, U: S, mu: Mu | None = None) -> R:
        assert U in self.source
        return self.operator.apply_inverse(U, mu=mu)

    def apply_adjoint(self, V: R, mu: Mu | None = None) -> S:
        assert V in self.range
        return self.operator.apply_inverse_adjoint(V, mu=mu)

    def _apply_inverse(self, V: R, mu: Mu | None, initial_guess: S | None) -> tuple[S, dict[str, Any]]:
        del initial_guess  # unused
        return self.operator.apply(V, mu=mu), {}

    def _apply_inverse_adjoint(self, U: S, mu: Mu | None, initial_guess: R | None) -> tuple[R, dict[str, Any]]:
        del initial_guess  # unused
        return self.operator.apply_adjoint(U, mu=mu), {}


class InverseAdjointOperator[R: VectorArray, S: VectorArray](Operator[R, S]):
    """Represents the inverse adjoint of a given |Operator|.

    Parameters
    ----------
    operator
        The |Operator| of which the inverse adjoint is formed.
    solver
        The |Solver| for the operator. Note that setting `solver`
        here will not override the solver for the wrapped operator.
        Rather it will replace its implementation of `apply`.
    name
        If not `None`, name of the operator.
    """

    linear = True

    def __init__(self, operator: Operator[R, S], solver: Solver | None = None, name: str | None = None):
        assert isinstance(operator, Operator)
        assert operator.linear

        self.operator = operator
        self.solver = solver
        self.name = name

        self.source = operator.source
        self.range = operator.range

    @property
    def H(self) -> 'InverseOperator[S, R]':
        return InverseOperator(self.operator, solver=self._adjoint_solver)

    def apply(self, U: S, mu: Mu | None = None) -> R:
        assert U in self.source
        return self.operator.apply_inverse_adjoint(U, mu=mu)

    def apply_adjoint(self, V: R, mu: Mu | None = None) -> S:
        assert V in self.range
        return self.operator.apply_inverse(V, mu=mu)

    def _apply_inverse(self, V: R, mu: Mu | None, initial_guess: S | None) -> tuple[S, dict[str, Any]]:
        del initial_guess  # unused
        return self.operator.apply_adjoint(V, mu=mu), {}

    def _apply_inverse_adjoint(self, U: S, mu: Mu | None, initial_guess: R | None) -> tuple[R, dict[str, Any]]:
        del initial_guess  # unused
        return self.operator.apply(U, mu=mu), {}


class AdjointOperator[R: VectorArray, S: VectorArray](Operator[R, S]):
    """Represents the adjoint of a given linear |Operator|.

    For a linear |Operator| `op` the adjoint `op^*` of `op` is given by::

        (op^*(v), u)_s = (v, op(u))_r,

    where `( , )_s` and `( , )_r` denote the inner products on the source
    and range space of `op`. If two products are given by `P_s` and `P_r`, then::

        op^*(v) = P_s^(-1) o op.H o P_r,

    Thus, if `( , )_s` and `( , )_r` are the Euclidean inner products,
    `op^*v` is simply given by application of the
    :attr:`adjoint <pymor.operators.interface.Operator.H>`
    |Operator|.

    Parameters
    ----------
    operator
        The |Operator| of which the adjoint is formed.
    source_product
        If not `None`, inner product |Operator| for the source |VectorSpace|
        w.r.t. which to take the adjoint.
    range_product
        If not `None`, inner product |Operator| for the range |VectorSpace|
        w.r.t. which to take the adjoint.
    with_apply_inverse
        If `True`, provide own :meth:`~pymor.operators.interface.Operator.apply_inverse`
        and :meth:`~pymor.operators.interface.Operator.apply_inverse_adjoint`
        implementations by calling these methods on the given `operator`.
        (Is set to `False` in the default implementation of
        :meth:`~pymor.operators.interface.Operator.apply_inverse_adjoint`.)
    solver
        The |Solver| for the operator.
    name
        If not `None`, name of the operator.
    """

    linear = True

    def __init__(self, operator: Operator[S, R], source_product: Operator[R, R] | None = None,
                 range_product: Operator[S, S] | None = None, with_apply_inverse: bool = True,
                 solver: Solver | None = None, name: str | None = None):
        assert isinstance(operator, Operator)
        assert operator.linear

        self.operator = operator
        self.source_product = source_product
        self.range_product = range_product
        self.with_apply_inverse = with_apply_inverse
        self.solver = solver
        self.name = name

        self.source = operator.range
        self.range = operator.source

    @property
    def H(self) -> 'Operator[S, R]':
        if not self.source_product and not self.range_product:
            adj = self.operator
            if adj_solver := self._adjoint_solver:
                adj = adj.with_(solver=adj_solver)
            return adj
        else:
            return super().H

    def apply(self, U: S, mu: Mu | None = None) -> R:
        assert U in self.source
        if self.range_product:
            U = self.range_product.apply(U)
        V = self.operator.apply_adjoint(U, mu=mu)
        if self.source_product:
            V = self.source_product.apply_inverse(V)
        return V

    def apply_adjoint(self, V: R, mu: Mu | None = None) -> S:
        assert V in self.range
        if self.source_product:
            V = self.source_product.apply_inverse(V)
        U = self.operator.apply(V, mu=mu)
        if self.range_product:
            U = self.range_product.apply(U)
        return U

    def _apply_inverse(self, V: R, mu: Mu | None, initial_guess: S | None) -> tuple[S, dict[str, Any]]:
        if self.source_product:
            V = self.source_product.apply(V)
        U = self.operator.apply_inverse_adjoint(V, mu=mu,
                                                initial_guess=initial_guess if not self.range_product else None)
        if self.range_product:
            U = self.range_product.apply_inverse(U)
        return U, {}

    def _apply_inverse_adjoint(self, U: S, mu: Mu | None, initial_guess: R | None) -> tuple[R, dict[str, Any]]:
        if self.range_product:
            U = self.range_product.apply_inverse(U)
        V = self.operator.apply_inverse(U, mu=mu,
                                        initial_guess=initial_guess if not self.source_product else None)
        if self.source_product:
            V = self.source_product.apply(V)
        return V, {}


class SelectionOperator[R: VectorArray, S: VectorArray](Operator[R, S]):
    """An |Operator| selected from a list of |Operators|.

    `operators[i]` is used if `parameter_functional(mu)` is less or
    equal than `boundaries[i]` and greater than `boundaries[i-1]`::

        -infty ------- boundaries[i] ---------- boundaries[i+1] ------- infty
                            |                        |
        --- operators[i] ---|---- operators[i+1] ----|---- operators[i+2]
                            |                        |

    Parameters
    ----------
    operators
        List of |Operators| from which one |Operator| is
        selected based on the given |parameter values|.
    parameter_functional
        The |ParameterFunctional| used for the selection of one |Operator|.
    boundaries
        The interval boundaries as defined above.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    def __init__(self, operators: Sequence[Operator[R, S]], parameter_functional: ParameterFunctional,
                 boundaries: Sequence[float] | np.ndarray, solver: Solver | None = None, name: str | None = None):
        assert len(operators) > 0
        assert len(boundaries) == len(operators) - 1
        # check that boundaries are ascending:
        for i in range(len(boundaries)-1):
            assert boundaries[i] <= boundaries[i+1]
        assert all(isinstance(op, Operator) for op in operators)
        assert all(op.source == operators[0].source for op in operators[1:])
        assert all(op.range == operators[0].range for op in operators[1:])
        operators = tuple(operators)
        boundaries = tuple(boundaries)

        self.operators = operators
        self.parameter_functional = parameter_functional
        self.boundaries = boundaries
        self.solver = solver
        self.name = name

        self.source = operators[0].source
        self.range = operators[0].range
        self.linear = all(op.linear for op in operators)

    @property
    def H(self) -> 'SelectionOperator[S, R]':
        return cast('SelectionOperator[S, R]',  # with_ cannot express the swapped type parameters
                    self.with_(operators=[op.H for op in self.operators], solver=self._adjoint_solver))

    def _get_operator_number(self, mu: Mu | None) -> int:
        value = cast(Real, self.parameter_functional.evaluate(mu))  # selection requires a real-valued functional
        for i in range(len(self.boundaries)):
            if self.boundaries[i] >= value:
                return i
        return len(self.boundaries)

    def assemble(self, mu: Mu | None = None) -> 'Operator[R, S]':
        assert self.parameters.assert_compatible(mu)
        op = self.operators[self._get_operator_number(mu)]
        op = op.assemble(mu)
        if self.solver:
            op = op.with_(solver=self.solver)
        return op

    def apply(self, U: S, mu: Mu | None = None) -> R:
        assert self.parameters.assert_compatible(mu)
        operator_number = self._get_operator_number(mu)
        return self.operators[operator_number].apply(U, mu=mu)

    def apply_adjoint(self, V: R, mu: Mu | None = None) -> S:
        assert self.parameters.assert_compatible(mu)
        op = self.operators[self._get_operator_number(mu)]
        return op.apply_adjoint(V, mu=mu)

    def as_range_array(self, mu: Mu | None = None) -> R:
        assert self.parameters.assert_compatible(mu)
        operator_number = self._get_operator_number(mu)
        return self.operators[operator_number].as_range_array(mu=mu)

    def as_source_array(self, mu: Mu | None = None) -> S:
        assert self.parameters.assert_compatible(mu)
        operator_number = self._get_operator_number(mu)
        return self.operators[operator_number].as_source_array(mu=mu)


def vector_array_to_selection_operator(array: VectorArray, time_instances: Sequence[float] | None = None,
                                       initial_time: float | None = None, end_time: float | None = None,
                                       name: str | None = None) -> SelectionOperator:
    """Create a |SelectionOperator| from a |VectorArray|.

    A |SelectionOperator| is created that selects an element from the |VectorArray| `array`
    depending on the time component of the parameter that is passed to the |Operator|.
    If `time_instances` is provided, these values are used for selection according to the
    behavior of the |SelectionOperator|.
    If `initial_time` and `end_time` are used, the time interval is split equidistantly where
    the number of subintervals is determined by the length of `array`.
    In time, the operator is therefore piecewise constant and the discontinuity points are
    at `t_i - eps`, i.e.::

        -infty ------- initial_time --------- t_1 ----------- t_2 --------------- ... --------------- t_{n-1} ----------- end_time ----------- infty
                                           |               |               |                       |                   |
        ---------------- array[0] ---------|--- array[1] --|--- array[2] --|----------...----------|---- array[n-2] ---|-------- array[n-1] --------
                                           |               |               |                       |                   |

    where `n = len(array)`, `t_i = initial_time + i * (end_time - initial_time) / n`,
    `eps = (end_time - initial_time) * machine_eps * n * 10`.

    Parameters
    ----------
    array
        |VectorArray| that is used to build |VectorArrayOperators| that can be selected
        using the created |SelectionOperator|.
    time_instances
        List of time instances used for selecting the element of the |VectorArray| `array`
        within the |SelectionOperator|.
        If `None`, `initial_time` and `end_time` need to be provided.
    initial_time
        If `time_instances` is not provided, the `initial_time` is used to determine the
        start of the time interval that is equidistantly divided into subintervals on
        which the |SelectionOperator| is piecewise constant.
    end_time
        Similar to `initial_time` but determines the end time of the time interval.
    name
        Name of the operator.

    Returns
    -------
    operator
        |SelectionOperator| where the selection of the element in the |VectorArray|
        is performed according to the time parameter.
    """  # noqa: W505,E501
    assert time_instances is not None or (initial_time is not None and end_time is not None)
    operators = [VectorArrayOperator(array[i], adjoint=False, name=name) for i in range(len(array))]
    parameter_functional = ProjectionParameterFunctional('t')
    if time_instances is None:
        assert initial_time is not None
        assert end_time is not None
        shift = (end_time - initial_time) * np.finfo(np.float64).eps * len(array) * 10
        boundaries = np.linspace(initial_time, end_time, len(array))[1:] - shift
    else:
        boundaries = time_instances
    return SelectionOperator(operators, parameter_functional, boundaries, name=name)


@defaults('raise_negative', 'tol')
def induced_norm(product: Operator, raise_negative=True, tol=1e-10, name: str | None = None) -> 'InducedNorm':
    """Obtain induced norm of an inner product.

    The norm of the vectors in a |VectorArray| U is calculated by
    calling ::

        product.pairwise_apply2(U, U, mu=mu).

    In addition, negative norm squares of absolute value smaller
    than `tol` are clipped to `0`.
    If `raise_negative` is `True`, a :exc:`ValueError` exception
    is raised if there are negative norm squares of absolute value
    larger than `tol`.

    Parameters
    ----------
    product
        The inner product |Operator| for which the norm is to be
        calculated.
    raise_negative
        If `True`, raise an exception if calculated norm is negative.
    tol
        See above.
    name
        Optional, if None product's name is used.

    Returns
    -------
    norm
        A function `norm(U, mu=None)` taking a |VectorArray| `U`
        as input together with the |parameter values| `mu` which
        are passed to the product.
    """
    return InducedNorm(product, raise_negative, tol, name)


class InducedNorm(ParametricObject):
    """Instantiated by :func:`induced_norm`. Do not use directly."""

    def __init__(self, product: Operator, raise_negative: bool, tol: float, name: str | None):
        name = name or product.name

        self.product = product
        self.raise_negative = raise_negative
        self.tol = tol
        self.name = name

    def __call__(self, U: VectorArray, mu: Mu | None = None) -> np.ndarray:
        norm_squared = self.product.pairwise_apply2(U, U, mu=mu).real
        if self.tol > 0:
            norm_squared = np.where(np.logical_and(0 > norm_squared, norm_squared > - self.tol),
                                    0, norm_squared)
        if self.raise_negative and np.any(norm_squared < 0):
            raise ValueError(f'norm is negative (square = {norm_squared})')
        return np.sqrt(norm_squared)


class NumpyConversionOperator(Operator):
    """Converts |VectorArrays| to |NumpyVectorArrays|.

    Note that the input |VectorArrays| need to support
    :meth:`~pymor.vectorarrays.interface.VectorArray.to_numpy`.
    For the adjoint,
    :meth:`~pymor.vectorarrays.interface.VectorSpace.from_numpy`
    needs to be implemented.

    Parameters
    ----------
    space
        The |VectorSpace| of the |VectorArrays| that are converted to
        |NumpyVectorArrays|.
    direction
        Either `'to_numpy'` or `'from_numpy'`. In case of `'to_numpy'`
        :meth:`apply` takes a |VectorArray| from `space` and returns
        a |NumpyVectorArray|. In case of `'from_numpy'`, :meth:`apply`
        takes a |NumpyVectorArray| and returns a |VectorArray| from
        `space`.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    linear = True

    def __init__(self, space: VectorSpace, direction: str = 'to_numpy', solver: Solver | None = None,
                 name: str | None = None):
        assert direction in ('to_numpy', 'from_numpy')

        self.space = space
        self.direction = direction
        self.solver = solver
        self.name = name

        if direction == 'to_numpy':
            self.source = space
            self.range = NumpyVectorSpace(space.dim)
        else:
            self.source = NumpyVectorSpace(space.dim)
            self.range = space

    @property
    def H(self) -> 'NumpyConversionOperator':
        return self.with_(direction='from_numpy' if self.direction == 'to_numpy' else 'to_numpy',
                          solver=self._adjoint_solver)

    def apply(self, U: VectorArray, mu: Mu | None = None) -> VectorArray:
        del mu  # unused
        assert U in self.source
        return self.range.from_numpy(U.to_numpy())

    def _apply_inverse(self, V: VectorArray, mu: Mu | None,
                       initial_guess: VectorArray | None) -> tuple[VectorArray, dict[str, Any]]:
        del mu, initial_guess  # unused
        return self.source.from_numpy(V.to_numpy()), {}

    def apply_adjoint(self, V: VectorArray, mu: Mu | None = None) -> VectorArray:
        del mu  # unused
        assert V in self.range
        return self.source.from_numpy(V.to_numpy())

    def _apply_inverse_adjoint(self, U: VectorArray, mu: Mu | None,
                               initial_guess: VectorArray | None) -> tuple[VectorArray, dict[str, Any]]:
        del mu, initial_guess  # unused
        return self.range.from_numpy(U.to_numpy()), {}


class LinearInputOperator[R: VectorArray](Operator[R, NumpyVectorArray]):
    """Operator representing the product B(mu)*input(t).

    Parameters
    ----------
    B
        The input |Operator|.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    source: NumpyVectorSpace

    linear = True

    def __init__(self, B: Operator[R, NumpyVectorArray], solver: Solver | None = None, name: str | None = None):
        self.B = B
        self.solver = solver
        self.name = name
        self.source = NumpyVectorSpace(1)
        self.range = B.range
        self.parameters_own = {'input': B.source.dim}

    def apply(self, U: NumpyVectorArray, mu: Mu | None = None) -> R:
        assert mu is not None
        return self.B.as_range_array(mu).lincomb(U.to_numpy() * mu['input'][..., np.newaxis])

    def as_range_array(self, mu: Mu | None = None) -> R:
        assert mu is not None
        return self.B.as_range_array(mu).lincomb(mu['input'])


class QuadraticFunctional[S: VectorArray](Operator[NumpyVectorArray, S]):
    r"""An |Operator| representing a quadratic functional.

    Given an operator :math:`A` acting on :math:`\mathbb{R}^d`, this class represents the functional

    .. math::

        \mathrm{op}\colon \mathbb{R}^d &\to \mathbb{R}^1, \\
                             u &\mapsto (A(u), u).

    Parameters
    ----------
    operator
        The |Operator| defining the quadratic functional.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    linear = False
    range: NumpyVectorSpace = NumpyVectorSpace(1)

    def __init__(self, operator: Operator[S, S], solver: Solver | None = None, name: str | None = None):
        assert operator.linear
        assert operator.source == operator.range

        self.operator = operator
        self.solver = solver
        self.name = name

        self.source = operator.source

    def apply(self, U: S, mu: Mu | None = None) -> NumpyVectorArray:
        assert U in self.source
        return self.range.from_numpy(self.operator.pairwise_apply2(U, U, mu).reshape(1, -1))

    def jacobian(self, U: S, mu: Mu | None = None) -> 'VectorFunctional':
        inner_vec = self.operator.apply_adjoint(U, mu) + self.operator.apply(U, mu)
        return VectorFunctional(inner_vec, solver=self._jacobian_solver)

    def d_mu(self, parameter: str, index: Integer = 1) -> 'QuadraticFunctional[S]':
        # the parameter derivative only takes effect on the inner operator
        return QuadraticFunctional(self.operator.d_mu(parameter, index), solver=self.solver)


class QuadraticProductFunctional[S: VectorArray](QuadraticFunctional[S]):
    r"""An |Operator| representing a quadratic functional by multiplying two linear functionals.

    Given linear operators :math:`A, B\colon \mathbb{R}^d \to \mathbb{R}^n`, this class represents
    the functional

    .. math::

        \mathrm{op}\colon \mathbb{R}^d &\to \mathbb{R}^1, \\
                             u &\mapsto (A(u), B(u)).

    Parameters
    ----------
    left
        The |Operator| that defines the left operator of the quadratic functional.
    right
        The |Operator| that defines the right operator of the quadratic functional.
    product
        The |Operator| that defines the inner product.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    linear = False
    range = NumpyVectorSpace(1)

    def __init__(self, left: Operator[Any, S], right: Operator[Any, S], product: Operator | None = None,
                 solver: Solver | None = None, name: str | None = None):
        assert left.source == right.source
        assert left.range == right.range
        assert product is None or (
            isinstance(product, Operator) and product.source == right.range
            and product.range == left.range)

        if product is None:
            super().__init__(left.H @ right, solver=solver, name=name)
        else:
            super().__init__(left.H @ product @ right, solver=solver, name=name)
        self.left = left
        self.right = right
        self.product = product

        self.source = left.source
