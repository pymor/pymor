# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Tests for the matrix format chosen by :meth:`~pymor.models.iosys.LTIModel.from_matrices`."""

import numpy as np
import pytest
import scipy.sparse as sps

from pymor.core.defaults import set_defaults
from pymor.models.iosys import LTIModel, _choose_matrix_format, sparse_max_density

pytestmark = pytest.mark.builtin

N = 10


def _dense_matrices():
    """Matrices of a small LTI system without any zero entries."""
    rng = np.random.default_rng(0)
    return {
        'A': rng.uniform(1, 2, (N, N)),
        'B': rng.uniform(1, 2, (N, 2)),
        'C': rng.uniform(1, 2, (3, N)),
        'D': rng.uniform(1, 2, (3, 2)),
        'E': rng.uniform(1, 2, (N, N)),
    }


def _sparse_matrices():
    """Matrices of a small LTI system with densities between 0.05 and 0.17."""
    return {
        'A': sps.diags(np.arange(1., N + 1), format='csc'),
        'B': sps.csc_matrix(([1.], ([0], [0])), shape=(N, 2)),
        'C': sps.csc_matrix(([1.], ([0], [0])), shape=(3, N)),
        'D': sps.csc_matrix(([1.], ([0], [0])), shape=(3, 2)),
        'E': sps.eye(N, format='csc'),
    }


@pytest.fixture
def set_max_density():
    """Set the `sparse_max_density` default for one test and restore it afterwards."""
    key = 'pymor.models.iosys.sparse_max_density.value'
    original = sparse_max_density()
    yield lambda value: set_defaults({key: value})
    set_defaults({key: original})


@pytest.mark.parametrize('name', 'ABCDE')
def test_dense_sparse_matrix_is_converted(name):
    matrices = _dense_matrices()
    dense = matrices[name]
    matrices[name] = sps.csc_matrix(dense)

    lti = LTIModel.from_matrices(**matrices)

    matrix = getattr(lti, name).matrix
    assert isinstance(matrix, np.ndarray)
    assert np.array_equal(matrix, dense)


def test_sparse_matrices_are_kept():
    lti = LTIModel.from_matrices(**_sparse_matrices())

    for name in 'ABCDE':
        assert sps.issparse(getattr(lti, name).matrix), name


def test_dense_matrices_are_kept():
    matrices = _dense_matrices()

    lti = LTIModel.from_matrices(**matrices)

    for name in 'ABCDE':
        assert getattr(lti, name).matrix is matrices[name], name


def test_explicit_zeros_do_not_count():
    """Only nonzero entries count towards the density, not explicitly stored zeros."""
    A = sps.csc_matrix(np.ones((N, N)))
    A.data[N:] = 0  # N^2 stored entries, but only N of them nonzero

    lti = LTIModel.from_matrices(A, np.ones((N, 1)), np.ones((1, N)))

    assert sps.issparse(lti.A.matrix)


@pytest.mark.parametrize(('max_density', 'converted'), [(0.05, True), (0.1, False), (1, False)])
def test_max_density_default(set_max_density, max_density, converted):
    set_max_density(max_density)
    A = sps.diags(np.arange(1., N + 1), format='csc')  # density 0.1

    lti = LTIModel.from_matrices(A, np.ones((N, 1)), np.ones((1, N)))

    assert isinstance(lti.A.matrix, np.ndarray) == converted


def test_conversion_can_be_disabled(set_max_density):
    set_max_density(1)
    A = sps.csc_matrix(np.ones((N, N)))

    lti = LTIModel.from_matrices(A, np.ones((N, 1)), np.ones((1, N)))

    assert sps.issparse(lti.A.matrix)


@pytest.mark.parametrize('shape', [(0, 3), (3, 0), (0, 0)])
def test_empty_matrix_is_kept(shape):
    matrix = sps.csc_matrix(shape)

    assert _choose_matrix_format(matrix) is matrix
