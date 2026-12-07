# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import numpy as np
import pytest

from pymor.algorithms.barycentric import evaluate_bary_a, evaluate_bary_b

pytestmark = pytest.mark.builtin


@pytest.mark.parametrize('infinity', [False, True])
@pytest.mark.parametrize('cached', [False, True])
@pytest.mark.parametrize('matrix', [False, True])
def test_evaluation(matrix, cached, infinity):
    # H(s) = residue / (s + 1)
    residue = np.array([[1., 2., 3.], [4., 5., 6.]]) + 0.2j
    if infinity:
        nodes, values, weights = np.array([0.]), np.stack([residue, 0 * residue]), np.array([1., 1.])
    else:
        nodes, values, weights = np.array([0., 1.]), np.stack([residue, residue / 2]), np.array([-1., 2.])
    weights = weights.astype(complex)
    scale = 7.
    if matrix:
        weights = weights[:, None, None] * np.array([[1., 0.2], [0., 1.]])
        evaluate = evaluate_bary_b
        weighted_values = weights @ values / scale if cached else None
    else:
        values = values.reshape(len(values), -1)
        evaluate = evaluate_bary_a
        weighted_values = weights[:, None] * values / scale if cached else None
    with np.errstate(over='raise', invalid='raise'):
        for s in [0., 1e-15j, 0.3j, 1 + 1e-15j, 2., 1e10j, np.inf]:
            for derivative in [False, True]:
                actual = evaluate(s, nodes, values, weights, weighted_values=weighted_values, value_scale=scale,
                                  derivative=derivative, infinity=infinity)
                if np.isinf(s):
                    expected = np.zeros_like(residue)
                else:
                    expected = -residue / (s + 1)**2 if derivative else residue / (s + 1)
                np.testing.assert_allclose(actual.reshape(2, 3), expected, rtol=1e-13, atol=1e-13)
