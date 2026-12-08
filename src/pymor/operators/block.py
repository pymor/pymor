# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Block |Operators|."""

from collections.abc import Iterator, Sequence
from typing import Any, cast

import numpy as np

from pymor.core.typing import Complex, Integer
from pymor.operators.constructions import IdentityOperator, ZeroOperator
from pymor.operators.interface import Operator
from pymor.parameters.base import Mu
from pymor.solvers.interface import Solver
from pymor.vectorarrays.block import BlockVectorArray, BlockVectorSpace
from pymor.vectorarrays.interface import VectorArray, VectorSpace


class BlockOperatorBase[R: VectorArray, S: VectorArray](Operator[R, S]):
    """Base block |Operator|."""

    blocked_source: bool
    blocked_range: bool
    adjoint_type: type['BlockOperatorBase']
    blocks: np.ndarray

    def _operators(self) -> Iterator[Operator]:
        """Iterator over operators."""
        for (i, j) in np.ndindex(self.blocks.shape):
            yield self.blocks[i, j]

    def __init__(self, blocks, range_spaces: Sequence[VectorSpace] | None = None,
                 source_spaces: Sequence[VectorSpace] | None = None, solver: Solver | None = None,
                 name: str | None = None):
        blocks = np.array(blocks)
        assert 1 <= blocks.ndim <= 2
        if self.blocked_source and self.blocked_range:
            assert blocks.ndim == 2
        elif self.blocked_source:
            if blocks.ndim == 1:
                blocks = blocks.reshape((1, len(blocks)))
        else:
            if blocks.ndim == 1:
                blocks = blocks.reshape((len(blocks), 1))
        assert all(isinstance(op, Operator) or op is None for op in blocks.ravel())

        def block_space(spaces: list[VectorSpace]) -> VectorSpace:
            assert len(spaces) > 0, 'block row/column without operators requires passing range_spaces/source_spaces'
            assert all(space == spaces[0] for space in spaces[1:])
            return spaces[0]

        num_rows, num_cols = blocks.shape
        if range_spaces is None:
            range_spaces = [block_space([op.range for op in blocks[i, :] if op is not None])
                            for i in range(num_rows)]
        else:
            range_spaces = list(range_spaces)
            assert len(range_spaces) == num_rows
        if source_spaces is None:
            source_spaces = [block_space([op.source for op in blocks[:, j] if op is not None])
                             for j in range(num_cols)]
        else:
            source_spaces = list(source_spaces)
            assert len(source_spaces) == num_cols
        assert all(isinstance(space, VectorSpace) for space in range_spaces + source_spaces)
        for (i, j), op in np.ndenumerate(blocks):
            if op is not None:
                assert op.range == range_spaces[i]
                assert op.source == source_spaces[j]

        # turn Nones to ZeroOperators
        for (i, j) in np.ndindex(blocks.shape):
            if blocks[i, j] is None:
                blocks[i, j] = ZeroOperator(range_spaces[i], source_spaces[j])

        self.blocks = blocks
        self.solver = solver
        self.name = name

        # empty blocks are now ZeroOperators, so the spaces can be determined from the blocks;
        # if self.source_spaces and self.range_spaces are not set to None,
        # op.with_(blocks=...) will fail when some spaces change.
        self.range_spaces: Sequence[VectorSpace] | None = None
        self.source_spaces: Sequence[VectorSpace] | None = None
        # whether source/range are BlockVectorSpaces is determined by blocked_source/blocked_range
        self.source = cast('VectorSpace[S]',
                           BlockVectorSpace(source_spaces) if self.blocked_source else source_spaces[0])
        self.range = cast('VectorSpace[R]', BlockVectorSpace(range_spaces) if self.blocked_range else range_spaces[0])
        self.num_source_blocks = len(source_spaces)
        self.num_range_blocks = len(range_spaces)
        self.linear = all(op.linear for op in self._operators())

    @property
    def H(self) -> 'BlockOperatorBase[S, R]':
        return self.adjoint_type(np.vectorize(lambda op: op.H)(self.blocks.T),
                                 solver=self._adjoint_solver)

    def apply(self, U: S, mu: Mu | None = None) -> R:
        assert U in self.source

        V_blocks: list[Any] = [None for i in range(self.num_range_blocks)]
        for (i, j), op in np.ndenumerate(self.blocks):
            if isinstance(op, ZeroOperator):
                Vi = op.range.zeros(len(U))
            else:
                Vi = op.apply(cast(BlockVectorArray, U).blocks[j] if self.blocked_source else U, mu=mu)
            if V_blocks[i] is None:
                V_blocks[i] = Vi
            else:
                V_blocks[i] += Vi

        return self.range.make_array(V_blocks) if self.blocked_range else V_blocks[0]

    def apply_adjoint(self, V: R, mu: Mu | None = None) -> S:
        assert V in self.range

        U_blocks: list[Any] = [None for j in range(self.num_source_blocks)]
        for (i, j), op in np.ndenumerate(self.blocks):
            if isinstance(op, ZeroOperator):
                Uj = op.source.zeros(len(V))
            else:
                Uj = op.apply_adjoint(cast(BlockVectorArray, V).blocks[i] if self.blocked_range else V, mu=mu)
            if U_blocks[j] is None:
                U_blocks[j] = Uj
            else:
                U_blocks[j] += Uj

        return self.source.make_array(U_blocks) if self.blocked_source else U_blocks[0]

    def assemble(self, mu: Mu | None = None) -> 'BlockOperatorBase[R, S]':
        blocks = np.empty(self.blocks.shape, dtype=object)
        for (i, j) in np.ndindex(self.blocks.shape):
            blocks[i, j] = self.blocks[i, j].assemble(mu)
        if np.all(blocks == self.blocks):
            return self
        else:
            return self.with_(blocks=blocks)

    def as_range_array(self, mu: Mu | None = None) -> R:

        def process_row(row, space):
            R = space.empty()
            for op in row:
                R.append(op.as_range_array(mu))
            return R

        subspaces = cast(BlockVectorSpace, self.range).subspaces if self.blocked_range else [self.range]
        blocks = [process_row(row, space) for row, space in zip(self.blocks, subspaces, strict=True)]
        return self.range.make_array(blocks) if self.blocked_range else blocks[0]

    def as_source_array(self, mu: Mu | None = None) -> S:

        def process_col(col, space):
            R = space.empty()
            for op in col:
                R.append(op.as_source_array(mu))
            return R

        subspaces = cast(BlockVectorSpace, self.source).subspaces if self.blocked_source else [self.source]
        blocks = [process_col(col, space) for col, space in zip(self.blocks.T, subspaces, strict=True)]
        return self.source.make_array(blocks) if self.blocked_source else blocks[0]

    def d_mu(self, parameter: str, index: Integer = 0) -> 'BlockOperatorBase[R, S]':
        blocks = np.empty(self.blocks.shape, dtype=object)
        for (i, j) in np.ndindex(self.blocks.shape):
            blocks[i, j] = self.blocks[i, j].d_mu(parameter, index)
        return self.with_(blocks=blocks)

    def jacobian(self, U: S, mu: Mu | None = None) -> 'BlockOperatorBase[R, S]':
        if self.linear:
            return self
        assert len(U) == 1
        jacs = np.empty(self.blocks.shape, dtype=object)
        for (i, j) in np.ndindex(self.blocks.shape):
            Uj = cast(BlockVectorArray, U).blocks[j] if self.blocked_source else U
            jacs[i, j] = self.blocks[i, j].jacobian(Uj, mu)
        return self.with_(blocks=jacs, solver=self._jacobian_solver)


class BlockOperator(BlockOperatorBase[BlockVectorArray, BlockVectorArray]):
    """A matrix of arbitrary |Operators|.

    This operator can be :meth:`applied <pymor.operators.interface.Operator.apply>`
    to a compatible :class:`BlockVectorArrays <pymor.vectorarrays.block.BlockVectorArray>`.

    Parameters
    ----------
    blocks
        Two-dimensional array-like where each entry is an |Operator| or `None`.
    """

    source: BlockVectorSpace
    range: BlockVectorSpace

    blocked_source = True
    blocked_range = True


class BlockRowOperator[R: VectorArray](BlockOperatorBase[R, BlockVectorArray]):
    """A row vector of arbitrary |Operators|."""

    source: BlockVectorSpace

    blocked_source = True
    blocked_range = False


class BlockColumnOperator[S: VectorArray](BlockOperatorBase[BlockVectorArray, S]):
    """A column vector of arbitrary |Operators|."""

    range: BlockVectorSpace

    blocked_source = False
    blocked_range = True


BlockOperator.adjoint_type = BlockOperator
BlockRowOperator.adjoint_type = BlockColumnOperator
BlockColumnOperator.adjoint_type = BlockRowOperator


class BlockProjectionOperator(BlockRowOperator):

    def __init__(self, block_space: BlockVectorSpace, component: int, solver: Solver | None = None,
                 name: str | None = None):
        assert isinstance(block_space, BlockVectorSpace)
        assert 0 <= component < len(block_space.subspaces)
        blocks = [ZeroOperator(block_space.subspaces[component], space) if i != component else IdentityOperator(space)
                  for i, space in enumerate(block_space.subspaces)]
        super().__init__(blocks, solver=solver, name=name)
        self.block_space = block_space
        self.component = component


class BlockEmbeddingOperator(BlockColumnOperator):

    def __init__(self, block_space: BlockVectorSpace, component: int, solver: Solver | None = None,
                 name: str | None = None):
        assert isinstance(block_space, BlockVectorSpace)
        assert 0 <= component < len(block_space.subspaces)
        blocks = [ZeroOperator(space, block_space.subspaces[component]) if i != component else IdentityOperator(space)
                  for i, space in enumerate(block_space.subspaces)]
        super().__init__(blocks, solver=solver, name=name)
        self.block_space = block_space
        self.component = component


class BlockDiagonalOperator(BlockOperator):
    """Block diagonal |Operator| of arbitrary |Operators|.

    This is a specialization of :class:`BlockOperator` for the
    block diagonal case.
    """

    def __init__(self, blocks, solver: Solver | None = None, name: str | None = None):
        blocks = np.array(blocks)
        assert 1 <= blocks.ndim <= 2
        if blocks.ndim == 2:
            blocks = np.diag(blocks)
        n = len(blocks)
        blocks2 = np.empty((n, n), dtype=object)
        for i, op in enumerate(blocks):
            blocks2[i, i] = op
        super().__init__(blocks2, solver=solver, name=name)

    def apply(self, U: BlockVectorArray, mu: Mu | None = None) -> BlockVectorArray:
        assert U in self.source
        V_blocks = [self.blocks[i, i].apply(U.blocks[i], mu=mu) for i in range(self.num_range_blocks)]
        return self.range.make_array(V_blocks)

    def apply_adjoint(self, V: BlockVectorArray, mu: Mu | None = None) -> BlockVectorArray:
        assert V in self.range
        U_blocks = [self.blocks[i, i].apply_adjoint(V.blocks[i], mu=mu) for i in range(self.num_source_blocks)]
        return self.source.make_array(U_blocks)

    def _apply_inverse(self, V: BlockVectorArray, mu: Mu | None,
                       initial_guess: BlockVectorArray | None) -> tuple[BlockVectorArray, dict[str, Any]]:
        U_blocks = [self.blocks[i, i].apply_inverse(V.blocks[i], mu=mu,
                                                    initial_guess=(initial_guess.blocks[i]
                                                                   if initial_guess is not None else None))
                    for i in range(self.num_source_blocks)]
        return self.source.make_array(U_blocks), {}

    def _apply_inverse_adjoint(self, U: BlockVectorArray, mu: Mu | None,
                               initial_guess: BlockVectorArray | None) -> tuple[BlockVectorArray, dict[str, Any]]:
        V_blocks = [self.blocks[i, i].apply_inverse_adjoint(U.blocks[i], mu=mu,
                                                            initial_guess=(initial_guess.blocks[i]
                                                                           if initial_guess is not None else None))
                    for i in range(self.num_source_blocks)]
        return self.range.make_array(V_blocks), {}

    def assemble(self, mu: Mu | None = None) -> 'BlockDiagonalOperator':
        blocks = np.empty((self.num_source_blocks,), dtype=object)
        assembled = True
        for i in range(self.num_source_blocks):
            block_i = self.blocks[i, i].assemble(mu)
            assembled = assembled and block_i == self.blocks[i, i]
            blocks[i] = block_i
        if assembled:
            return self
        else:
            return self.with_(blocks=blocks)


class SecondOrderModelOperator(BlockOperator):
    r"""BlockOperator appearing in SecondOrderModel.to_lti().

    This represents a block operator

    .. math::
        \mathcal{A} =
        \begin{bmatrix}
            \alpha I & \beta I \\
            B & A
        \end{bmatrix},

    which satisfies

    .. math::
        \mathcal{A}^H
        &=
        \begin{bmatrix}
            \overline{\alpha} I & B^H \\
            \overline{\beta} I & A^H
        \end{bmatrix}, \\
        \mathcal{A}^{-1}
        &=
        \begin{bmatrix}
            (\alpha A - \beta B)^{-1} A & -\beta (\alpha A - \beta B)^{-1} \\
            -(\alpha A - \beta B)^{-1} B & \alpha (\alpha A - \beta B)^{-1}
        \end{bmatrix}, \\
        \mathcal{A}^{-H}
        &=
        \begin{bmatrix}
            A^H (\alpha A - \beta B)^{-H}
            & -B^H (\alpha A - \beta B)^{-H} \\
            -\overline{\beta} (\alpha A - \beta B)^{-H}
            & \overline{\alpha} (\alpha A - \beta B)^{-H}
        \end{bmatrix}.

    Parameters
    ----------
    alpha
        Scalar.
    beta
        Scalar.
    A
        |Operator|.
    B
        |Operator|.
    """

    def __init__(self, alpha: Complex, beta: Complex, A: Operator, B: Operator, solver: Solver | None = None,
                 name: str | None = None):
        eye = IdentityOperator(A.source)
        super().__init__([[alpha * eye, beta * eye],
                          [B, A]],
                          solver=solver, name=name)
        self.alpha = alpha
        self.beta = beta
        self.A = A
        self.B = B

    def apply(self, U: BlockVectorArray, mu: Mu | None = None) -> BlockVectorArray:
        assert U in self.source
        V_blocks = [self.alpha * U.blocks[0] + self.beta * U.blocks[1],
                    self.B.apply(U.blocks[0], mu=mu) + self.A.apply(U.blocks[1], mu=mu)]
        return self.range.make_array(V_blocks)

    def apply_adjoint(self, V: BlockVectorArray, mu: Mu | None = None) -> BlockVectorArray:
        assert V in self.range
        U_blocks = [self.alpha.conjugate() * V.blocks[0] + self.B.apply_adjoint(V.blocks[1], mu=mu),
                    self.beta.conjugate() * V.blocks[0] + self.A.apply_adjoint(V.blocks[1], mu=mu)]
        return self.source.make_array(U_blocks)

    def _apply_inverse(self, V: BlockVectorArray, mu: Mu | None,
                       initial_guess: BlockVectorArray | None) -> tuple[BlockVectorArray, dict[str, Any]]:
        del initial_guess  # unused
        aAmbB = (self.alpha * self.A - self.beta * self.B).assemble(mu=mu)
        aAmbB_V1 = aAmbB.apply_inverse(V.blocks[1])
        aAmbB_A_V0 = aAmbB.apply_inverse(self.A.apply(V.blocks[0], mu=mu))
        aAmbB_B_V0 = aAmbB.apply_inverse(self.B.apply(V.blocks[0], mu=mu))
        U_blocks = [aAmbB_A_V0 - self.beta * aAmbB_V1,
                    self.alpha * aAmbB_V1 - aAmbB_B_V0]
        return self.source.make_array(U_blocks), {}

    def _apply_inverse_adjoint(self, U: BlockVectorArray, mu: Mu | None,
                               initial_guess: BlockVectorArray | None) -> tuple[BlockVectorArray, dict[str, Any]]:
        del initial_guess  # unused
        aAmbB = (self.alpha * self.A - self.beta * self.B).assemble(mu=mu)
        aAmbB_U0 = aAmbB.apply_inverse_adjoint(U.blocks[0])
        aAmbB_U1 = aAmbB.apply_inverse_adjoint(U.blocks[1])
        V_blocks = [self.A.apply_adjoint(aAmbB_U0, mu=mu) - self.B.apply_adjoint(aAmbB_U1, mu=mu),
                    self.alpha.conjugate() * aAmbB_U1 - self.beta.conjugate() * aAmbB_U0]
        return self.range.make_array(V_blocks), {}

    def assemble(self, mu: Mu | None = None) -> 'SecondOrderModelOperator':
        A = self.A.assemble(mu)
        B = self.B.assemble(mu)
        if A == self.A and B == self.B:
            return self
        else:
            return self.with_(A=A, B=B)
