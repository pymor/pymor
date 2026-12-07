# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import pickle

import numpy as np
import pytest
import scipy.linalg as spla

from pymor.models.barycentric import BarycentricRationalTransferFunction
from pymor.models.iosys import LTIModel
from pymor.models.pole_residue import PoleResidueTransferFunction
from pymor.models.transfer_function import TransferFunction
from pymortests.models.iosys_add_sub_mul import (
    assert_tf_add,
    assert_tf_mul,
    assert_tf_sub,
    get_model,
    name_list,
)

pytestmark = pytest.mark.builtin


form_list = [
    ('bary-A', 'left', ()),
    ('bary-A', 'left', (2, 3)),
    ('bary-B', 'left', (2, 3)),
    ('bary-B', 'right', (2, 3)),
]


def get_data(form, side, shape, infinity, rng):
    nodes = np.array([-1., 0.5j, 2.])
    if infinity:
        nodes = np.r_[nodes, np.inf]
    n = len(nodes)
    values = rng.normal(size=(n, *shape)) + 1j * rng.normal(size=(n, *shape))
    weights = 1 + rng.random(n)
    if form == 'bary-B':
        k = shape[0 if side == 'left' else 1]
        weights = weights[:, None, None] * (np.eye(k) + 0.2 * rng.normal(size=(n, k, k)))
    return nodes, values, weights


def reference(s, nodes, values, weights, side):
    # numerator and denominator multiplied by the node polynomial to avoid division by zero
    F = values if values.ndim == 3 else values[:, None, None]
    W = weights if weights.ndim == 3 else weights[:, None, None]
    C = W * F if weights.ndim == 1 else W @ F if side == 'left' else F @ W
    finite = np.isfinite(nodes)
    N, D, dN, dD = 0, 0, 0, 0
    for i in range(len(nodes)):
        poly = np.poly(nodes[finite & (np.arange(len(nodes)) != i)])
        b, db = np.polyval(poly, s), np.polyval(np.polyder(poly), s)
        N, D, dN, dD = N + b * C[i], D + b * W[i], dN + db * C[i], dD + db * W[i]
    if weights.ndim == 1:
        H = N / D[0, 0]
        return H, (dN - dD[0, 0] * H) / D[0, 0]
    if side == 'left':
        H = spla.solve(D, N)
        return H, spla.solve(D, dN - dD @ H)
    H = spla.solve(D.T, N.T).T
    return H, spla.solve(D.T, (dN - H @ dD).T).T


@pytest.mark.parametrize('infinity', [False, True])
@pytest.mark.parametrize(('form', 'side', 'shape'), form_list)
def test_evaluation(form, side, shape, infinity, rng):
    nodes, values, weights = get_data(form, side, shape, infinity, rng)
    tf = BarycentricRationalTransferFunction(nodes, values, weights, side=side)
    assert tf.form == form
    for s in [-1 + 1e-14j, 0.5j + 1e-14, 0.3j, 5 + 2j, 1e4j]:
        H, dH = reference(s, nodes, values, weights, side)
        np.testing.assert_allclose(tf.eval_tf(s), H.reshape(tf.dim_output, tf.dim_input), rtol=1e-10)
        np.testing.assert_allclose(tf.eval_dtf(s), dH.reshape(tf.dim_output, tf.dim_input), rtol=1e-10)
    for z, F in zip(nodes, values, strict=True):
        np.testing.assert_array_equal(tf.eval_tf(z), F.reshape(tf.dim_output, tf.dim_input))
    assert np.all(tf.eval_dtf(np.inf) == 0)


@pytest.mark.parametrize('infinity', [False, True])
@pytest.mark.parametrize('scale', [1e-160, 1., 1e200])
@pytest.mark.parametrize(('form', 'side', 'shape'), form_list[1:])
def test_extreme_scales(form, side, shape, scale, infinity):
    # H(s) = residue / (s / scale + 1)
    residue = np.arange(1., 7.).reshape(shape) + 0.2j
    if infinity:
        nodes, values, weights = [np.inf, 0.], [0 * residue, residue], np.array([1. / scale, 1.])
    else:
        nodes, values, weights = [0., scale], [residue, residue / 2], np.array([-1., 2.])
    if scale == 1:
        weights = 1e300 * (1 + 1j) * weights
    if form == 'bary-B':
        matrix = np.eye(shape[0 if side == 'left' else 1], dtype=complex)
        matrix[0, -1] = 0.2j
        weights = weights[:, None, None] * matrix
    tf = BarycentricRationalTransferFunction(nodes, np.array(values), weights, side=side)
    with np.errstate(over='raise', invalid='raise'):
        for s in [0., 1e-320j, 0.3j, 1 + 1e-15j, 5j]:
            np.testing.assert_allclose(tf.eval_tf(scale * s), residue / (s + 1), rtol=1e-12)
            np.testing.assert_allclose(scale * tf.eval_dtf(scale * s), -residue / (s + 1)**2, rtol=1e-12)


@pytest.mark.parametrize('k', [0, 1, 2])
def test_poles_and_constant(k):
    # H(s) = residue / (s + 1) with scalar weights (k = 0) or k x k matrix weights
    residue = np.ones((2, 3)) if k == 2 else np.ones((1, 3))
    weights = np.array([-1., 2.])
    if k:
        weights = weights[:, None, None] * np.eye(k)
    tf = BarycentricRationalTransferFunction([0, 1], [residue, residue / 2], weights)
    assert tf.form == ('bary-B' if k == 2 else 'bary-A')
    np.testing.assert_allclose(tf.eval_tf(1j), residue / (1j + 1))
    with pytest.raises(spla.LinAlgError):
        tf.eval_tf(-1)
    constant = BarycentricRationalTransferFunction([2], [residue], weights[:1])
    for s in [2, 0.3j, np.inf]:
        np.testing.assert_array_equal(constant.eval_tf(s), residue)
        assert np.all(constant.eval_dtf(s) == 0)


def test_underflowing_products():
    # the product of the second weight and value underflows, but is needed for the derivative
    small, large = 1e-200, 1e200
    tf = BarycentricRationalTransferFunction([0., small, large], [0., 1., 2 * large], [1., small, 1.])
    np.testing.assert_allclose(tf.eval_dtf(0.), [[-3.]], rtol=1e-14)


@pytest.mark.parametrize('infinity', [False, True])
@pytest.mark.parametrize(('form', 'side', 'shape'), form_list)
def test_add_sub_neg(form, side, shape, infinity, rng):
    nodes, values, weights = get_data(form, side, shape, infinity, rng)
    a = BarycentricRationalTransferFunction(nodes, values, weights, side=side, sampling_time=0.1)
    b = a.with_(values=rng.normal(size=values.shape))
    for result, left, right in ((a + b, 1, 1), (a - b, 1, -1), (-a, -1, 0)):
        assert type(result) is BarycentricRationalTransferFunction
        np.testing.assert_array_equal(result.weights, a.weights)
        for s in [0., 0.3j]:
            np.testing.assert_allclose(result.eval_tf(s), left * a.eval_tf(s) + right * b.eval_tf(s))
    c = a.with_(nodes=nodes + 0.1)
    for result, check in ((a + c, assert_tf_add), (a - c, assert_tf_sub)):
        assert type(result) is TransferFunction
        check(a, c, result, False)


@pytest.mark.parametrize('barycentric_first', [False, True])
@pytest.mark.parametrize('name', name_list)
def test_mixed_arithmetic(name, barycentric_first):
    tf = BarycentricRationalTransferFunction([0, 1], [2, 1], [-1, 2], sampling_time=0.1)
    other = get_model(name, 0.1, True)
    m1, m2 = (tf, other) if barycentric_first else (other, tf)
    for result, check in ((m1 + m2, assert_tf_add), (m1 - m2, assert_tf_sub), (m1 * m2, assert_tf_mul)):
        assert type(result) is TransferFunction
        check(m1, m2, result, True)


@pytest.mark.parametrize('barycentric_first', [False, True])
def test_rectangular_composition(barycentric_first):
    tf = BarycentricRationalTransferFunction([0, 1], [np.ones((3, 2)), 0.5 * np.ones((3, 2))], [-1, 2])
    m, p = (4, 2) if barycentric_first else (3, 4)
    other = LTIModel.from_matrices(np.array([[-2.]]), np.ones((1, m)), np.ones((p, 1)))
    m1, m2 = (tf, other) if barycentric_first else (other, tf)
    result = m1 * m2
    assert (result.dim_output, result.dim_input) == (m1.dim_output, m2.dim_input)
    assert_tf_mul(m1, m2, result, False)


@pytest.mark.parametrize('infinity', [False, True])
@pytest.mark.parametrize(('form', 'side', 'shape'), form_list)
def test_numerator_and_denominator(form, side, shape, infinity, rng):
    nodes, values, weights = get_data(form, side, shape, infinity, rng)
    tf = BarycentricRationalTransferFunction(nodes, values, weights, side=side, sampling_time=0.1)
    numerator, denominator = tf.numerator, tf.denominator
    for factor in (numerator, denominator):
        assert type(factor) is PoleResidueTransferFunction
        assert factor.sampling_time == 0.1
        assert (factor.D is not None) == infinity
        assert np.array_equal(np.unique(factor.poles), np.unique(nodes[np.isfinite(nodes)]))
    for s in [0.3j, -0.7]:
        N, D = numerator.eval_tf(s), denominator.eval_tf(s)
        if form == 'bary-A':
            H = N / D[0, 0]
        elif side == 'left':
            H = spla.solve(D, N)
        else:
            H = spla.solve(D.T, N.T).T
        np.testing.assert_allclose(H, tf.eval_tf(s), rtol=1e-12)


def test_strictly_proper_lti():
    lti = LTIModel.from_matrices(np.diag([-1., -2., -3.]), np.ones((3, 1)), np.array([[1., 2., 3.]]))
    nodes = np.array([0.5j, 1j, 3j])
    values = np.array([lti.transfer_function.eval_tf(s)[0, 0] for s in nodes])
    # weights from the null space of the Loewner matrix with a column for the node at infinity
    points = np.array([0.1j, 2j, 5j, 7j])
    samples = np.array([lti.transfer_function.eval_tf(s)[0, 0] for s in points])
    loewner = np.column_stack([(samples - F) / (points - z) for z, F in zip(nodes, values, strict=True)] + [samples])
    weights = spla.null_space(loewner)[:, 0]
    tf = BarycentricRationalTransferFunction(np.r_[nodes, np.inf], np.r_[values, 0], weights)
    assert tf.is_strictly_proper
    assert tf.denominator.order == 3
    for s in [0., 0.3j, 10j, 100.]:
        np.testing.assert_allclose(tf.eval_tf(s), lti.transfer_function.eval_tf(s), rtol=1e-12)


def test_is_strictly_proper():
    tf = BarycentricRationalTransferFunction([0, 1, np.inf], np.zeros((3, 2, 3)), [1, 2, 3])
    assert tf.is_strictly_proper
    assert (tf + tf).is_strictly_proper
    values = np.zeros((3, 2, 3))
    values[2, 1, 2] = 1.
    assert not tf.with_(values=values).is_strictly_proper
    # H(inf) = 0 without a node at infinity
    tf = BarycentricRationalTransferFunction([0, 1], [1, -1], [1, 1])
    assert tf.eval_tf(np.inf) == 0
    assert not tf.is_strictly_proper


def test_copy_and_pickle(rng):
    nodes, values, weights = get_data('bary-B', 'right', (2, 3), True, rng)
    tf = BarycentricRationalTransferFunction(nodes, values, weights, side='right', name='example')
    expected = tf.eval_tf(0.3j)
    values[:] = 0
    restored = pickle.loads(pickle.dumps(tf))
    for model in (tf, restored):
        assert not model.values.flags.writeable
        assert model.name == 'example'
        np.testing.assert_array_equal(model.eval_tf(0.3j), expected)


@pytest.mark.parametrize('args', [
    ([], [], []),
    ([[0]], [1], [1]),
    ([0, 0], [1, 2], [1, 1]),
    ([0], [1, 2], [1]),
    ([0], np.empty((1, 0, 2)), [1]),
    ([0, np.nan], [1, 0], [1, 1]),
    ([np.inf], [1], [1]),
    ([np.inf, 0, -np.inf], [0, 1, 0], [1, 1, 1]),
    ([0], [np.inf], [1]),
    ([0], [1], [0]),
    ([0], [1], np.zeros((1, 1, 1))),
    ([0], np.ones((1, 2, 3)), np.ones((1, 3, 3))),
    ([0, 1], [1, 2], [1, -1]),
    ([0, 1], np.ones((2, 2, 3)), np.array([1, -1])[:, None, None] * np.eye(2)),
    ([0, 1], [1, 2], [1e-300, 1e300]),
])
def test_validation(args):
    with pytest.raises(AssertionError):
        BarycentricRationalTransferFunction(*args)
