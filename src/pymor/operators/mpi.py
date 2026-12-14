# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""MPI distributed |Operators|."""

from typing import cast

import numpy as np

from pymor.core.typing import Complex
from pymor.operators.constructions import LincombOperator, VectorArrayOperator
from pymor.operators.interface import Operator
from pymor.parameters.base import Mu
from pymor.solvers.interface import Solver
from pymor.solvers.mpi import MPISolver
from pymor.tools import mpi
from pymor.vectorarrays.interface import Indices, VectorArray, VectorSpace
from pymor.vectorarrays.mpi import (
    MPIVectorArray,
    MPIVectorSpace,
    RegisteredLocalSpace,
    _indexed,
    _register_local_space,
)


class MPIOperator(Operator):
    """MPI distributed |Operator|.

    Given a single-rank implementation of an |Operator|, this
    wrapper class uses the event loop from :mod:`pymor.tools.mpi`
    to allow an MPI distributed usage of the |Operator|.

    Instances of `MPIOperator` can be used on rank 0 like any
    other (non-distributed) |Operator|.

    Note, however, that the underlying |Operator| implementation
    needs to be MPI aware. For instance, the operator's `apply`
    method has to perform the necessary MPI communication to
    obtain all DOFs hosted on other MPI ranks which are required
    for the local operator evaluation.

    Instead of instantiating :class:`MPIOperator` directly, it
    is usually preferable to use :func:`mpi_wrap_operator` instead.

    Parameters
    ----------
    obj_id
        :class:`~pymor.tools.mpi.ObjectId` of the local |Operators|
        on each rank.
    mpi_range
        Set to `True` if the range of the |Operator| is MPI distributed.
    mpi_source
        Set to `True` if the source of the |Operator| is MPI distributed.
    with_apply2
        Set to `True` if the operator implementation has its own
        MPI aware implementation of `apply2` and `pairwise_apply2`.
        Otherwise, the default implementations using `apply` and
        :meth:`~pymor.vectorarrays.interface.VectorArray.inner`
        will be used.
    pickle_local_spaces
        If `pickle_local_spaces` is `False`, a unique identifier
        is computed for each local source/range |VectorSpace|, which is then
        transferred to rank 0 instead of the true |VectorSpace|. This
        allows the usage of :class:`~pymor.vectorarrays.mpi.MPIVectorArray`
        even when the local |VectorSpaces| are not picklable.
    space_type
        This class will be used to wrap the local |VectorArrays|
        returned by the local operators into an MPI distributed
        |VectorArray| managed from rank 0. By default,
        :class:`~pymor.vectorarrays.mpi.MPIVectorSpace` will be used,
        other options are :class:`~pymor.vectorarrays.mpi.MPIVectorSpaceAutoComm`
        and :class:`~pymor.vectorarrays.mpi.MPIVectorSpaceNoComm`.
    """

    def __init__(self, obj_id: mpi.ObjectId, mpi_range: bool, mpi_source: bool, with_apply2: bool = False,
                 pickle_local_spaces: bool = True, space_type: type[MPIVectorSpace] = MPIVectorSpace,
                 solver: Solver | None = None, name: str | None = None):
        assert mpi_source or mpi_range

        self.obj_id = obj_id
        self.mpi_range = mpi_range
        self.mpi_source = mpi_source
        self.with_apply2 = with_apply2
        self.pickle_local_spaces = pickle_local_spaces
        self.space_type = space_type
        self.solver = solver
        self.name = name

        self.op = op = mpi.get_object(obj_id)
        self.linear = op.linear
        self.parameters = op.parameters
        self.parameters_own = op.parameters_own
        self.parameters_internal = op.parameters_internal
        self.name = name or op.name
        if mpi_source:
            local_spaces = mpi.call(_MPIOperator_get_local_spaces, obj_id, True, pickle_local_spaces)
            if all(ls == local_spaces[0] for ls in local_spaces):
                local_spaces = (local_spaces[0],)
            self.source = space_type(local_spaces)
        else:
            self.source = op.source
        if mpi_range:
            local_spaces = mpi.call(_MPIOperator_get_local_spaces, obj_id, False, pickle_local_spaces)
            if all(ls == local_spaces[0] for ls in local_spaces):
                local_spaces = (local_spaces[0],)
            self.range = space_type(local_spaces)
        else:
            self.range = op.range

    def apply(self, U: VectorArray, mu: Mu | None = None) -> VectorArray:
        assert U in self.source
        assert self.parameters.assert_compatible(mu)
        U_ind = U.ind
        U_arg = cast(MPIVectorArray, U).impl.obj_id if self.mpi_source else U
        if self.mpi_range:
            return self.range.make_array(
                mpi.call(mpi.function_call_manage, _MPIOperator_apply, self.obj_id, U_arg, U_ind, mu))
        else:
            return mpi.call(mpi.function_call, _MPIOperator_apply, self.obj_id, U_arg, U_ind, mu)

    def as_range_array(self, mu: Mu | None = None) -> VectorArray:
        assert self.parameters.assert_compatible(mu)
        assert self.mpi_range
        return self.range.make_array(mpi.call(mpi.method_call_manage, self.obj_id, 'as_range_array', mu=mu))

    def as_source_array(self, mu: Mu | None = None) -> VectorArray:
        assert self.parameters.assert_compatible(mu)
        assert self.mpi_source
        return self.source.make_array(mpi.call(mpi.method_call_manage, self.obj_id, 'as_source_array', mu=mu))

    def apply2(self, V: VectorArray, U: VectorArray, mu: Mu | None = None) -> np.ndarray:
        if not self.with_apply2:
            return super().apply2(V, U, mu=mu)
        assert V in self.range
        assert U in self.source
        assert self.parameters.assert_compatible(mu)
        U_ind, V_ind = U.ind, V.ind
        U_arg = cast(MPIVectorArray, U).impl.obj_id if self.mpi_source else U
        V_arg = cast(MPIVectorArray, V).impl.obj_id if self.mpi_range else V
        return mpi.call(mpi.function_call, _MPIOperator_apply2, self.obj_id, V_arg, V_ind, U_arg, U_ind, mu)

    def pairwise_apply2(self, V: VectorArray, U: VectorArray, mu: Mu | None = None) -> np.ndarray:
        if not self.with_apply2:
            return super().pairwise_apply2(V, U, mu=mu)
        assert V in self.range
        assert U in self.source
        assert self.parameters.assert_compatible(mu)
        U_ind, V_ind = U.ind, V.ind
        U_arg = cast(MPIVectorArray, U).impl.obj_id if self.mpi_source else U
        V_arg = cast(MPIVectorArray, V).impl.obj_id if self.mpi_range else V
        return mpi.call(mpi.function_call, _MPIOperator_pairwise_apply2, self.obj_id, V_arg, V_ind, U_arg, U_ind,
                        mu)

    def apply_adjoint(self, V: VectorArray, mu: Mu | None = None) -> VectorArray:
        assert V in self.range
        assert self.parameters.assert_compatible(mu)
        V_ind = V.ind
        V_arg = cast(MPIVectorArray, V).impl.obj_id if self.mpi_range else V
        if self.mpi_source:
            return self.source.make_array(
                mpi.call(mpi.function_call_manage, _MPIOperator_apply_adjoint, self.obj_id, V_arg, V_ind, mu)
            )
        else:
            return mpi.call(mpi.function_call, _MPIOperator_apply_adjoint, self.obj_id, V_arg, V_ind, mu)

    def jacobian(self, U: VectorArray, mu: Mu | None = None) -> 'MPIOperator':
        assert U in self.source
        assert self.mpi_source
        assert self.parameters.assert_compatible(mu)
        return self.with_(obj_id=mpi.call(mpi.function_call_manage, _MPIOperator_jacobian,
                                          self.obj_id, cast(MPIVectorArray, U).impl.obj_id, U.ind, mu))

    def assemble(self, mu: Mu | None = None) -> 'MPIOperator':
        assert self.parameters.assert_compatible(mu)
        assembled_op = mpi.call(_MPIOperator_assemble, self.obj_id, mu)
        if assembled_op is not None:
            return self.with_(obj_id=assembled_op)
        else:
            return self

    def _assemble_lincomb(self, operators: list[Operator], coefficients: list[Complex], identity_shift: Complex = 0.,
                          name: str | None = None) -> 'MPIOperator | None':
        if not all(isinstance(op, MPIOperator) for op in operators):
            return None
        mpi_ops = cast(list[MPIOperator], operators)  # all() does not narrow
        obj_id = mpi.call(_MPIOperator_assemble_lincomb, [op.obj_id for op in mpi_ops], coefficients, identity_shift,
                          name=name)
        op = mpi.get_object(obj_id)
        if op is None:
            return None
        else:
            return self.with_(obj_id=obj_id)

    def restricted(self, dofs: np.ndarray) -> tuple[Operator, np.ndarray]:
        retval: tuple[Operator, np.ndarray] | None = mpi.call(mpi.function_call, _MPIOperator_restriced, self.obj_id,
                                                              dofs)
        if retval is None:
            raise NotImplementedError
        return retval


def _MPIOperator_get_local_spaces(self: mpi.ObjectId, source: bool,
                                  pickle_local_spaces: bool) -> tuple[VectorSpace | RegisteredLocalSpace, ...] | None:
    op = mpi.get_object(self)
    local_space = op.source if source else op.range
    if not pickle_local_spaces:
        local_space = _register_local_space(local_space)
    local_spaces = mpi.comm.gather(local_space, root=0)
    if mpi.rank0:
        assert isinstance(local_spaces, list)
        return tuple(local_spaces)
    return None


def _MPIOperator_apply(self: Operator, U: VectorArray, U_ind: Indices, mu: Mu | None) -> VectorArray:
    return self.apply(_indexed(U, U_ind), mu=mu)


def _MPIOperator_apply2(self: Operator, V: VectorArray, V_ind: Indices, U: VectorArray, U_ind: Indices,
                        mu: Mu | None) -> np.ndarray:
    return self.apply2(_indexed(V, V_ind), _indexed(U, U_ind), mu=mu)


def _MPIOperator_pairwise_apply2(self: Operator, V: VectorArray, V_ind: Indices, U: VectorArray, U_ind: Indices,
                                 mu: Mu | None) -> np.ndarray:
    return self.pairwise_apply2(_indexed(V, V_ind), _indexed(U, U_ind), mu=mu)


def _MPIOperator_apply_adjoint(self: Operator, V: VectorArray, V_ind: Indices, mu: Mu | None) -> VectorArray:
    return self.apply_adjoint(_indexed(V, V_ind), mu=mu)


def _MPIOperator_jacobian(self: Operator, U: VectorArray, U_ind: Indices, mu: Mu | None) -> Operator:
    return self.jacobian(_indexed(U, U_ind), mu=mu)


def _MPIOperator_assemble_lincomb(operators: list[mpi.ObjectId], coefficients: list[Complex], identity_shift: Complex,
                                  name: str | None) -> mpi.ObjectId:
    local_operators = [mpi.get_object(op) for op in operators]
    return mpi.manage_object(local_operators[0]._assemble_lincomb(local_operators, coefficients, identity_shift,
                                                                  name=name))


def _MPIOperator_restriced(self: Operator, dofs: np.ndarray) -> tuple[Operator, np.ndarray] | None:
    try:
        return self.restricted(dofs)
    except NotImplementedError:
        return None


def _MPIOperator_assemble(self: mpi.ObjectId, mu: Mu | None) -> mpi.ObjectId | None:
    op = mpi.get_object(self)
    assembled_op = op.assemble(mu)
    if assembled_op is not op:
        return mpi.manage_object(assembled_op)
    else:
        return None


def mpi_wrap_operator(obj_id: mpi.ObjectId, mpi_range: bool, mpi_source: bool, with_apply2: bool = False,
                      pickle_local_spaces: bool = True, space_type: type[MPIVectorSpace] = MPIVectorSpace) -> Operator:
    """Wrap MPI distributed local |Operators| as a global |Operator| on rank 0.

    Given MPI distributed local |Operators| referred to by the
    :class:`~pymor.tools.mpi.ObjectId` `obj_id`, return a new |Operator|
    which manages these distributed operators from rank 0. This
    is done by instantiating :class:`MPIOperator`. Additionally, the
    structure of the wrapped operators is preserved. E.g. |LincombOperators|
    will be wrapped as a |LincombOperator| of :class:`MPIOperators <MPIOperator>`.

    Parameters
    ----------
    See :class:`MPIOperator`.

    Returns
    -------
    op
        The wrapped |Operator|.
    """
    op = mpi.get_object(obj_id)
    solver_id = mpi.call(_mpi_wrap_operator_manage_solver, obj_id)
    solver = MPISolver(solver_id)
    if isinstance(op, LincombOperator):
        obj_ids = mpi.call(_mpi_wrap_operator_LincombOperator_manage_operators, obj_id)
        return LincombOperator([mpi_wrap_operator(o, mpi_range, mpi_source, with_apply2, pickle_local_spaces,
                                                  space_type)
                                for o in obj_ids], op.coefficients, solver=solver, name=op.name)
    elif isinstance(op, VectorArrayOperator):
        array_obj_id, local_spaces = mpi.call(_mpi_wrap_operator_VectorArrayOperator_manage_array,
                                              obj_id, pickle_local_spaces)
        if all(ls == local_spaces[0] for ls in local_spaces):
            local_spaces = (local_spaces[0],)
        return VectorArrayOperator(space_type(local_spaces).make_array(array_obj_id),
                                   adjoint=op.adjoint, solver=solver, name=op.name)
    else:
        return MPIOperator(obj_id, mpi_range, mpi_source, with_apply2, pickle_local_spaces, space_type,
                           solver=solver, name=op.name)


def _mpi_wrap_operator_manage_solver(obj_id: mpi.ObjectId) -> mpi.ObjectId | None:
    op = mpi.get_object(obj_id)
    solver_id = mpi.manage_object(op.solver) if op.solver else None
    if mpi.rank0:
        return solver_id
    return None


def _mpi_wrap_operator_LincombOperator_manage_operators(obj_id: mpi.ObjectId) -> list[mpi.ObjectId] | None:
    op = mpi.get_object(obj_id)
    obj_ids = [mpi.manage_object(o) for o in op.operators]
    if mpi.rank0:
        return obj_ids
    return None


def _mpi_wrap_operator_VectorArrayOperator_manage_array(
        obj_id: mpi.ObjectId, pickle_local_spaces: bool
) -> tuple[mpi.ObjectId, tuple[VectorSpace | RegisteredLocalSpace, ...]] | None:
    op = mpi.get_object(obj_id)
    array_obj_id = mpi.manage_object(op.array)
    local_space = op.array.space
    if not pickle_local_spaces:
        local_space = _register_local_space(local_space)
    local_spaces = mpi.comm.gather(local_space, root=0)
    if mpi.rank0:
        assert isinstance(local_spaces, list)
        return array_obj_id, tuple(local_spaces)
    return None
