# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Empirically interpolated |Operators|."""

import weakref
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
from scipy.linalg import lu_factor, lu_solve, solve_triangular

from pymor.operators.constructions import (
    ComponentProjectionOperator,
    ConcatenationOperator,
    VectorArrayOperator,
    ZeroOperator,
)
from pymor.operators.interface import Operator
from pymor.operators.numpy import NumpyMatrixOperator
from pymor.parameters.base import Mu
from pymor.solvers.interface import Solver
from pymor.vectorarrays.interface import VectorArray
from pymor.vectorarrays.numpy import NumpyVectorArray, NumpyVectorSpace


class EmpiricalInterpolatedOperator[R: VectorArray, S: VectorArray](Operator[R, S]):
    r"""Interpolate an |Operator| using Empirical Operator Interpolation.

    Let :math:`L` be an |Operator|, :math:`0 \leq c_1, \ldots, c_M < \mathtt{L.range.dim}`
    indices of interpolation DOFs and let
    :math:`b_1, \ldots, b_M \in \mathbb{R}^{\mathtt{L.range.dim}}` be collateral basis vectors.
    If moreover :math:`\psi_j(U)` denotes the :math:`j`-th component of :math:`U`,
    the empirical interpolation :math:`L_{\mathrm{EI}}` of :math:`L`
    w.r.t. the given data is given by

    .. math::

        L_{\mathrm{EI}}(U, \mu) = \sum_{i=1}^M b_i \lambda_i,

    where the coefficients :math:`\lambda_i` are chosen such that

    .. math::

        \psi_{c_i}(L_{\mathrm{EI}}(U, \mu)) = \psi_{c_i}(L(U, \mu)), \qquad i = 1, \ldots, M.

    Since the original operator only has to be evaluated at the given interpolation
    DOFs, |EmpiricalInterpolatedOperator| calls
    :meth:`~pymor.operators.interface.Operator.restricted`
    to obtain a restricted version of the operator which is used
    to quickly obtain the required evaluations. If the `restricted` method, is not
    implemented, the full operator will be evaluated (which will lead to
    the same result, but without any speedup).

    The interpolation DOFs and the collateral basis can be generated using
    the algorithms provided in the :mod:`pymor.algorithms.ei` module.


    Parameters
    ----------
    operator
        The |Operator| to interpolate.
    interpolation_dofs
        List or 1D |NumPy array| of the interpolation DOFs :math:`c_1, \ldots, c_M`.
    collateral_basis
        |VectorArray| containing the collateral basis :math:`b_1, \ldots, b_M`.
    triangular
        If `True`, assume that :math:`\psi_{c_i}(b_j) = 0` for :math:`i < j`, which means
        that the interpolation matrix is triangular.
    solver
        The |Solver| for the operator.
    name
        Name of the operator.
    """

    def __init__(self, operator: Operator[R, S], interpolation_dofs: Sequence[int] | np.ndarray, collateral_basis: R,
                 triangular: bool, solver: Solver | None = None, name: str | None = None):
        assert isinstance(operator, Operator)
        assert isinstance(collateral_basis, VectorArray)
        assert collateral_basis in operator.range
        assert len(interpolation_dofs) == len(collateral_basis)

        self.source = operator.source
        self.range = operator.range
        self.linear = operator.linear
        self.solver = solver
        self.name = name or f'{operator.name}_interpolated'

        self._operator: weakref.ref[Operator[R, S]] | Operator[R, S] = weakref.ref(operator)
        interpolation_dofs = np.array(interpolation_dofs, dtype=np.int32)
        self.interpolation_dofs = interpolation_dofs
        self.triangular = triangular

        if len(interpolation_dofs) > 0:
            try:
                self.restricted_operator, self.source_dofs = operator.restricted(interpolation_dofs)
            except NotImplementedError:
                self.logger.warning('Operator has no "restricted" method. The full operator will be evaluated.')
                self._operator = operator
            interpolation_matrix = collateral_basis.dofs(interpolation_dofs)
            self.interpolation_matrix = interpolation_matrix
            if not triangular:
                self.lu_factors = lu_factor(self.interpolation_matrix)
        self.collateral_basis = collateral_basis.copy()

    @property
    def operator(self) -> Operator[R, S] | None:
        """The interpolated |Operator|.

        If a restricted operator is used, only a weak reference to the operator is kept,
        so `None` is returned if the operator has been deleted.
        """
        if isinstance(self._operator, weakref.ref):
            return self._operator()
        else:
            return self._operator

    def apply(self, U: S, mu: Mu | None = None) -> R:
        assert self.parameters.assert_compatible(mu)
        if len(self.interpolation_dofs) == 0:
            return self.range.zeros(len(U))

        if hasattr(self, 'restricted_operator'):
            U_dofs = NumpyVectorSpace.make_array(U.dofs(self.source_dofs))
            AU = self.restricted_operator.apply(U_dofs, mu=mu)
        else:
            operator = self.operator
            assert operator is not None  # no weak reference without restricted operator
            AU = NumpyVectorSpace.make_array(operator.apply(U, mu=mu).dofs(self.interpolation_dofs))
        try:
            if self.triangular:
                interpolation_coefficients = solve_triangular(self.interpolation_matrix, AU.to_numpy(),
                                                              lower=True, unit_diagonal=True)
            else:
                interpolation_coefficients = lu_solve(self.lu_factors, AU.to_numpy())
        except ValueError:  # this exception occurs when AU contains NaNs ...
            interpolation_coefficients = np.empty((len(self.collateral_basis), len(AU))) + np.nan
        return self.collateral_basis.lincomb(interpolation_coefficients)

    def jacobian(self, U: S, mu: Mu | None = None) -> Operator[R, S]:
        assert self.parameters.assert_compatible(mu)

        if len(self.interpolation_dofs) == 0:
            if isinstance(self.source, NumpyVectorSpace) and isinstance(self.range, NumpyVectorSpace):
                # narrowing source/range does not narrow R, S
                return cast(Operator[R, S], NumpyMatrixOperator(np.zeros((self.range.dim, self.source.dim)),
                                                                solver=self._jacobian_solver))
            else:
                return ZeroOperator(self.range, self.source, solver=self._jacobian_solver)
        elif not hasattr(self, 'restricted_operator'):
            operator = self.operator
            assert operator is not None  # no weak reference without restricted operator
            return EmpiricalInterpolatedOperator(operator.jacobian(U, mu=mu), self.interpolation_dofs,
                                                 self.collateral_basis, self.triangular, solver=self._jacobian_solver)
        else:
            restricted_source = self.restricted_operator.source
            U_dofs = restricted_source.make_array(U.dofs(self.source_dofs))
            JU = self.restricted_operator.jacobian(U_dofs, mu=mu) \
                                         .apply(restricted_source.make_array(np.eye(len(self.source_dofs))))
            try:
                if self.triangular:
                    interpolation_coefficients = solve_triangular(self.interpolation_matrix, JU.to_numpy(),
                                                                  lower=True, unit_diagonal=True)
                else:
                    interpolation_coefficients = lu_solve(self.lu_factors, JU.to_numpy())
            except ValueError:  # this exception occurs when AU contains NaNs ...
                interpolation_coefficients = np.empty((len(self.collateral_basis), len(JU))) + np.nan
            J = self.collateral_basis.lincomb(interpolation_coefficients)
            if isinstance(J.space, NumpyVectorSpace):
                J = NumpyMatrixOperator(J.to_numpy())
            else:
                J = VectorArrayOperator(J)
            return ConcatenationOperator([J, ComponentProjectionOperator(self.source_dofs, self.source)],
                                         solver=self._jacobian_solver)

    def __getstate__(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        del d['_operator']
        return d


class ProjectedEmpiricalInterpolatedOperator(Operator[NumpyVectorArray, NumpyVectorArray]):
    """A projected |EmpiricalInterpolatedOperator|."""

    source: NumpyVectorSpace

    def __init__(self, restricted_operator: Operator[NumpyVectorArray, NumpyVectorArray],
                 interpolation_matrix: np.ndarray, source_basis_dofs: NumpyVectorArray,
                 projected_collateral_basis: NumpyVectorArray, triangular: bool, solver: Solver | None = None,
                 name: str | None = None):

        name = name or f'{restricted_operator.name}_projected'

        self.restricted_operator = restricted_operator
        self.interpolation_matrix = interpolation_matrix
        self.source_basis_dofs = source_basis_dofs
        self.projected_collateral_basis = projected_collateral_basis
        self.triangular = triangular
        self.solver = solver
        self.name = name

        self.source = NumpyVectorSpace(len(source_basis_dofs))
        self.range = projected_collateral_basis.space
        self.linear = restricted_operator.linear
        if not triangular:
            self.lu_factors = lu_factor(self.interpolation_matrix)

    def apply(self, U: NumpyVectorArray, mu: Mu | None = None) -> NumpyVectorArray:
        assert self.parameters.assert_compatible(mu)
        U_dofs = self.source_basis_dofs.lincomb(U.to_numpy())
        AU = self.restricted_operator.apply(U_dofs, mu=mu)
        try:
            if self.triangular:
                interpolation_coefficients = solve_triangular(self.interpolation_matrix, AU.to_numpy(),
                                                              lower=True, unit_diagonal=True)
            else:
                interpolation_coefficients = lu_solve(self.lu_factors, AU.to_numpy())
        except ValueError:  # this exception occurs when AU contains NaNs ...
            interpolation_coefficients = np.empty((len(self.projected_collateral_basis), len(AU))) + np.nan
        return self.projected_collateral_basis.lincomb(interpolation_coefficients)

    def jacobian(self, U: NumpyVectorArray, mu: Mu | None = None) -> Operator[NumpyVectorArray, NumpyVectorArray]:
        assert len(U) == 1
        assert self.parameters.assert_compatible(mu)

        if self.interpolation_matrix.shape[0] == 0:
            return NumpyMatrixOperator(np.zeros((self.range.dim, self.source.dim)), solver=self._jacobian_solver)

        U_dofs = self.source_basis_dofs.lincomb(U.to_numpy()[:, 0])
        J = self.restricted_operator.jacobian(U_dofs, mu=mu).apply(self.source_basis_dofs)
        try:
            if self.triangular:
                interpolation_coefficients = solve_triangular(self.interpolation_matrix, J.to_numpy(),
                                                              lower=True, unit_diagonal=True)
            else:
                interpolation_coefficients = lu_solve(self.lu_factors, J.to_numpy())
        except ValueError:  # this exception occurs when J contains NaNs ...
            interpolation_coefficients = (np.empty((len(self.projected_collateral_basis),
                                                    len(self.source_basis_dofs)))
                                          + np.nan)
        M = self.projected_collateral_basis.lincomb(interpolation_coefficients)
        if isinstance(M.space, NumpyVectorSpace):
            return NumpyMatrixOperator(M.to_numpy(), solver=self._jacobian_solver)
        else:
            return VectorArrayOperator(M, solver=self._jacobian_solver)

    def with_cb_dim(self, dim: int) -> 'ProjectedEmpiricalInterpolatedOperator':
        assert dim <= self.restricted_operator.range.dim

        interpolation_matrix = self.interpolation_matrix[:dim, :dim]

        restricted_operator, source_dofs = self.restricted_operator.restricted(np.arange(dim))

        old_pcb = self.projected_collateral_basis
        projected_collateral_basis = NumpyVectorSpace.make_array(old_pcb.to_numpy()[:, :dim])

        old_sbd = self.source_basis_dofs
        source_basis_dofs = NumpyVectorSpace.make_array(old_sbd.to_numpy()[source_dofs, :])

        return ProjectedEmpiricalInterpolatedOperator(restricted_operator, interpolation_matrix,
                                                      source_basis_dofs, projected_collateral_basis, self.triangular,
                                                      solver=self.solver, name=self.name)
