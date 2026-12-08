# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Canonically symplectic form |Operator|."""

from pymor.operators.block import BlockOperator
from pymor.operators.constructions import IdentityOperator
from pymor.solvers.interface import Solver
from pymor.vectorarrays.block import BlockVectorSpace


class CanonicalSymplecticFormOperator(BlockOperator):
    """|Operator| representing a canonically symplectic form.

    Parameters
    ----------
    phase_space
        The phase space of a |SymplecticBasis|.
    """

    def __init__(self, phase_space: BlockVectorSpace, solver: Solver | None = None, name: str | None = None):
        assert isinstance(phase_space, BlockVectorSpace)
        assert len(phase_space.subspaces) == 2
        assert phase_space.subspaces[0] == phase_space.subspaces[1]

        half_space = phase_space.subspaces[0]
        super().__init__([[None, IdentityOperator(half_space)],
                          [-IdentityOperator(half_space), None]],
                         solver=solver, name=name)
        self.phase_space = phase_space
