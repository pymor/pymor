# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import numpy as np
import pytest

from pymor.analyticalproblems.expressions import Array, Constant, sin
from pymor.discretizers.builtin import RectGrid, TriaGrid
from pymor.operators.numpy import NumpyMatrixOperator
from pymor.vectorarrays.numpy import NumpyVectorSpace
from pymortests.base import runmodule

pytestmark = pytest.mark.builtin


def test_with_newtype():
    g = RectGrid(num_intervals=(99, 99))
    g2 = g.with_(new_type=TriaGrid, domain=([0, 0], [2, 2]))

    assert isinstance(g2, TriaGrid)
    assert g2.num_intervals == (99, 99)
    assert np.all(g2.domain == ([0, 0], [2, 2]))


def _make_repr_objects():
    return [
        Array([Constant(1), Constant(2)]),
        sin(Constant(1)),
        NumpyVectorSpace.from_numpy(np.arange(3.)[None, :]),
        NumpyMatrixOperator(np.eye(2)),
    ]


@pytest.mark.parametrize('obj', _make_repr_objects(), ids=lambda o: type(o).__name__)
def test_format_repr_accepts_override(obj):
    # _format_repr overrides have to accept `override` and forward it to the base class
    name = next(iter(type(obj)._init_arguments))
    assert '<overridden>' in obj._format_repr(100, 0, override={name: '<overridden>'})


def test_format_repr_override_from_subclass():
    class MyOperator(NumpyMatrixOperator):

        def _format_repr(self, max_width, verbosity, override={}):
            return super()._format_repr(max_width, verbosity, override={'solver': None, **override})

    op = MyOperator(np.eye(2))
    assert 'solver' not in repr(op)
    assert '<2x2 dense>' in repr(op)
    assert '<overridden>' in op._format_repr(100, 0, override={'matrix': '<overridden>'})


if __name__ == '__main__':
    runmodule(filename=__file__)
