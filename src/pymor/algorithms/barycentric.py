# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Evaluation of rational functions in barycentric form."""

import numpy as np
import scipy.linalg as spla


def evaluate_bary_a(s, nodes, values, weights, *, weighted_values=None, value_scale=1., derivative=False,
                    infinity=False):
    r"""Evaluate a rational function in barycentric form with scalar weights.

    This function evaluates the bary-A form (see Section 3 in :cite:`GG21`)

    .. math::
        H(s) = \frac{\sum_{i = 1}^n w_i F_i / (s - z_i)}{\sum_{i = 1}^n w_i / (s - z_i)}

    or its derivative using the nearest-node rescaling of Algorithm 1 in :cite:`DZ26`.
    If `infinity` is `True`, :math:`w_\infty F_\infty` is added to the numerator and
    :math:`w_\infty` to the denominator, such that :math:`H(\infty) = F_\infty`.

    Parameters
    ----------
    s
        The evaluation point as a complex number, possibly infinite.
    nodes
        |NumPy array| of shape `(n,)` of distinct finite support nodes.
    values
        |NumPy array| of shape `(N,)` or `(N, k)` of support values, where `N = n + 1` if
        `infinity` is `True` and `N = n` otherwise.
    weights
        |NumPy array| of shape `(N,)` of nonzero weights.
    weighted_values
        |NumPy array| `weights[:, None] * values / value_scale` (without the new axis if
        `values` is 1D) or `None`. If `None`, the products are computed during evaluation,
        which avoids losing underflowing products.
    value_scale
        The positive number by which `values` are divided in `weighted_values`.
    derivative
        If `True`, evaluate the derivative instead.
    infinity
        If `True`, the last entries of `values`, `weights` and `weighted_values` correspond
        to a support node at infinity.

    Returns
    -------
    The value of :math:`H` or its derivative at `s` as a |NumPy array| of shape
    `values.shape[1:]`.
    """
    if len(nodes) == 1 and not infinity:
        _check_point(s)
        return np.zeros_like(values[0]) if derivative else values[0]
    q, qprime, j, at_node = _coefficients(s, nodes, derivative, infinity, weights)
    if at_node and not derivative:
        return values[j]
    denominator = q.dot(weights)
    if denominator == 0:
        raise spla.LinAlgError('Singular barycentric denominator.')
    numerator_values = _scale_values(values, value_scale) if weighted_values is None else weighted_values
    if at_node:
        value = _scale_values(values[j], value_scale)
    else:
        coefficients = q * weights if weighted_values is None else q
        value = coefficients.dot(numerator_values)
        value /= denominator
    if derivative:
        dcoefficients = qprime * weights if weighted_values is None else qprime
        dvalue = dcoefficients.dot(numerator_values)
        dvalue -= value * qprime.dot(weights)
        dvalue /= denominator
        value = dvalue
    value *= value_scale
    return value


def evaluate_bary_b(s, nodes, values, weights, *, weighted_values=None, value_scale=1., derivative=False,
                    infinity=False):
    r"""Evaluate a rational function in barycentric form with matrix weights.

    This function evaluates the left bary-B form (see Section 3 in :cite:`GG21`)

    .. math::
        H(s) =
        \left(\sum_{i = 1}^n W_i / (s - z_i)\right)^{-1}
        \left(\sum_{i = 1}^n W_i F_i / (s - z_i)\right)

    or its derivative using the nearest-node rescaling of Algorithm 1 in :cite:`DZ26`.
    If `infinity` is `True`, :math:`W_\infty F_\infty` is added to the numerator and
    :math:`W_\infty` to the denominator, such that :math:`H(\infty) = F_\infty`.
    The right bary-B form can be evaluated by transposing `values`, `weights` and the
    result.

    Parameters
    ----------
    s
        The evaluation point as a complex number, possibly infinite.
    nodes
        |NumPy array| of shape `(n,)` of distinct finite support nodes.
    values
        |NumPy array| of shape `(N, p, m)` of support values, where `N = n + 1` if
        `infinity` is `True` and `N = n` otherwise.
    weights
        |NumPy array| of shape `(N, p, p)` of nonsingular weights.
    weighted_values
        |NumPy array| `weights @ values / value_scale` or `None`. If `None`, the products are
        computed during evaluation.
    value_scale
        The positive number by which `values` are divided in `weighted_values`.
    derivative
        If `True`, evaluate the derivative instead.
    infinity
        If `True`, the last entries of `values`, `weights` and `weighted_values` correspond
        to a support node at infinity.

    Returns
    -------
    The value of :math:`H` or its derivative at `s` as a |NumPy array| of shape `(p, m)`.
    """
    if len(nodes) == 1 and not infinity:
        _check_point(s)
        return np.zeros_like(values[0]) if derivative else values[0]
    q, qprime, j, at_node = _coefficients(s, nodes, derivative, infinity, weights)
    if at_node and not derivative:
        return values[j]
    n, size = weights.shape[:2]
    # for column-major blocks, as prepared by BarycentricRationalTransferFunction,
    # these are views and the matrices passed to LAPACK are column-major
    flat_weights = weights.swapaxes(1, 2).reshape(n, -1)
    denominator = q.dot(flat_weights).reshape(size, size).T
    factors = _factorize(denominator, overwrite_a=True)
    if weighted_values is None:
        weighted_values = weights @ _scale_values(values, value_scale)
    flat_weighted_values = weighted_values.swapaxes(1, 2).reshape(n, -1)
    if at_node:
        value = _scale_values(values[j], value_scale)
    else:
        numerator = q.dot(flat_weighted_values).reshape(-1, size).T
        value = _solve(factors, numerator)
    if derivative:
        dN = qprime.dot(flat_weighted_values).reshape(-1, size).T
        dD = qprime.dot(flat_weights).reshape(size, size).T
        dN -= dD @ value
        value = _solve(factors, dN)
    value *= value_scale
    return value


def _check_point(s):
    assert getattr(s, 'ndim', None) == 0 or np.isscalar(s) or np.ndim(s) == 0
    at_infinity = not np.isfinite(s)
    if at_infinity:
        assert not np.isnan(s)
    return at_infinity


def _coefficients(s, nodes, derivative, infinity=False, weights=None):
    """Rescaled basis functions and their derivatives.

    Returns the rescaled basis functions `q`, their derivatives `qprime` (or `None`),
    the index `j` of the nearest node and whether `s` is a support node.
    If `infinity` is `True`, the last entries of `q` and `qprime` correspond to the
    constant basis function of the node at infinity.
    """
    n = len(nodes)
    if _check_point(s):
        if infinity:
            q = np.zeros(n + 1, dtype=nodes.dtype)
            q[n] = 1
            return q, np.zeros_like(q) if derivative else None, n, True
        q = np.ones(n, dtype=nodes.dtype)
        return q, np.zeros_like(q) if derivative else None, 0, False
    delta = s - nodes
    j = abs(delta).argmin()
    nearest_delta = delta[j]
    delta[j] = 1
    q = nearest_delta / delta
    q[j] = 1
    # if the term of the node at infinity dominates, rescaling by s - z_j leads to
    # cancellation in the derivative, so rescale by the constant nearest_delta instead
    far = infinity and abs(weights[j]).max() < abs(nearest_delta) * abs(weights[n]).max()
    qprime = None
    if derivative:
        if far:
            qprime = -q / delta
            qprime[j] = -1 / nearest_delta
        else:
            # divide twice to avoid overflow
            qprime = (nodes[j] - nodes) / delta
            qprime /= delta
            qprime[j] = 0
    if infinity:
        q = np.append(q, nearest_delta)
        if derivative:
            qprime = np.append(qprime, 0 if far else 1)
    return q, qprime, j, nearest_delta == 0


def _scale_values(array, scale):
    # divide real and imaginary parts separately, which is also safe for subnormal scales
    if scale == 1:
        return array
    normalized = np.empty_like(array)
    normalized.real = np.real(array) / scale
    if np.iscomplexobj(array):
        normalized.imag = np.imag(array) / scale
    return normalized


def _normalize(array):
    # abs of complex numbers can overflow, so use real and imaginary parts
    scale = max(np.max(abs(array.real)), np.max(abs(array.imag)))
    if scale == 0:
        return array.copy(), 1.
    normalized = _scale_values(array, scale)
    assert not np.any((array != 0) & (normalized == 0))
    return normalized, scale


def _is_nonsingular(matrix):
    getrf = spla.lapack.zgetrf if matrix.dtype.kind == 'c' else spla.lapack.dgetrf
    info = getrf(matrix)[2]
    assert info >= 0
    return info == 0


def _factorize(matrix, overwrite_a=False):
    getrf = spla.lapack.zgetrf if matrix.dtype.kind == 'c' else spla.lapack.dgetrf
    lu, pivots, info = getrf(matrix, overwrite_a=overwrite_a)
    assert info >= 0
    if info > 0:
        raise spla.LinAlgError('Singular barycentric denominator.')
    return lu, pivots


def _solve(factors, rhs):
    lu, pivots = factors
    getrs = spla.lapack.zgetrs if lu.dtype.kind == 'c' else spla.lapack.dgetrs
    value, info = getrs(lu, pivots, rhs, overwrite_b=True)
    assert info == 0
    return value
