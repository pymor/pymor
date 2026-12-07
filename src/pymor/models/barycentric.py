# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Transfer functions in barycentric form."""

import numpy as np

from pymor.algorithms.barycentric import _is_nonsingular, _normalize, evaluate_bary_a, evaluate_bary_b
from pymor.models.pole_residue import PoleResidueTransferFunction
from pymor.models.transfer_function import TransferFunction


class BarycentricRationalTransferFunction(TransferFunction):
    r"""Transfer functions in barycentric form.

    This class describes input-output systems given by a transfer function in
    barycentric form. For scalar weights :math:`w_i`, this is the bary-A form
    (see Section 3 in :cite:`GG21`)

    .. math::
        H(s) = \frac{\sum_{i = 1}^n w_i F_i / (s - z_i)}{\sum_{i = 1}^n w_i / (s - z_i)},

    where :math:`z_i` are the support nodes and :math:`F_i \in \mathbb{C}^{p \times m}` the
    support values. For matrix weights :math:`W_i \in \mathbb{C}^{p \times p}`, this is the
    left bary-B form

    .. math::
        H(s) =
        \left(\sum_{i = 1}^n W_i / (s - z_i)\right)^{-1}
        \left(\sum_{i = 1}^n W_i F_i / (s - z_i)\right),

    and for :math:`W_i \in \mathbb{C}^{m \times m}` the right bary-B form

    .. math::
        H(s) =
        \left(\sum_{i = 1}^n F_i W_i / (s - z_i)\right)
        \left(\sum_{i = 1}^n W_i / (s - z_i)\right)^{-1}.

    In all cases, :math:`H(z_i) = F_i`. The transfer function is evaluated using the
    nearest-node rescaling of Algorithm 1 in :cite:`DZ26`.

    One of the support nodes can be infinite. Its weight :math:`w_\infty` and value
    :math:`F_\infty` add the terms :math:`w_\infty F_\infty` and :math:`w_\infty` to the
    numerator and the denominator, respectively (analogously for matrix weights). This
    increases the order by one and gives :math:`H(\infty) = F_\infty`. In particular,
    :math:`H` is strictly proper if :math:`F_\infty = 0`. For discrete-time systems,
    :math:`F_\infty` is the feedthrough term, not the value at the Nyquist frequency.
    Without a node at infinity, the sum of the weights has to be nonzero (nonsingular), such
    that :math:`H` is proper.

    Parameters
    ----------
    nodes
        |NumPy array| of shape `(n,)` of distinct support nodes, of which at most one is
        infinite.
    values
        |NumPy array| of shape `(n,)` (SISO) or `(n, p, m)` of support values.
    weights
        |NumPy array| of shape `(n,)` of nonzero scalar weights or of shape `(n, p, p)`
        (left form) or `(n, m, m)` (right form) of nonsingular matrix weights.
    side
        `'left'` or `'right'`, the side of the bary-B form. Ignored for scalar weights.
    sampling_time
        `0` if the system is continuous-time, otherwise a positive number that denotes the
        sampling time (in seconds).
    name
        Name of the system.
    """

    nodes: np.ndarray
    """The support nodes."""

    values: np.ndarray
    """The support values."""

    weights: np.ndarray
    """The weights."""

    side: str
    """The side of the bary-B form."""

    form: str
    """`'bary-A'` for scalar weights (or `1 x 1` matrix weights), otherwise `'bary-B'`."""

    def __init__(self, nodes, values, weights, *, side='left', sampling_time=0, name=None):
        sampling_time = float(sampling_time)
        assert np.isfinite(sampling_time)
        assert sampling_time >= 0
        assert side in ('left', 'right')
        arrays = [np.asarray(a) for a in (nodes, values, weights)]
        dtype = np.result_type(*arrays, np.float64)
        assert dtype.kind in 'fc'
        nodes, values, weights = (np.array(a, dtype=dtype) for a in arrays)
        assert nodes.ndim == 1
        n = len(nodes)
        infinite = np.isinf(nodes)
        infinity = bool(infinite.any())
        assert not np.any(np.isnan(nodes))
        assert infinite.sum() <= 1
        assert not infinite.all()
        assert len(np.unique(nodes)) == n
        assert values.ndim in (1, 3)
        assert values.shape[0] == n
        assert 0 not in values.shape
        assert np.all(np.isfinite(values))
        assert np.all(np.isfinite(weights))

        matrix_values = values.reshape(n, 1, 1) if values.ndim == 1 else values
        p, m = matrix_values.shape[1:]
        k = p if side == 'left' else m
        assert weights.shape in ((n,), (n, k, k))

        # the normalization avoids overflow and cancels in the quotient
        normalized_weights, _ = _normalize(weights)
        normalized_values, value_scale = _normalize(matrix_values)
        if weights.ndim == 1:
            assert np.all(weights != 0)
            assert infinity or normalized_weights.sum() != 0
        else:
            assert all(_is_nonsingular(weight) for weight in normalized_weights)
            assert infinity or _is_nonsingular(normalized_weights.sum(axis=0))
            if k == 1:
                normalized_weights = normalized_weights[:, 0, 0]

        super().__init__(m, p, self._evaluate, dtf=self._evaluate_derivative,
                         sampling_time=sampling_time, name=name)

        self.nodes, self.values, self.weights = nodes, values, weights
        self.side = side
        self._matrix_values = matrix_values
        self._value_scale = value_scale
        self.form = 'bary-B' if normalized_weights.ndim == 3 else 'bary-A'

        # the evaluation functions expect the node at infinity last
        order = np.argsort(infinite, kind='stable')
        eval_values = matrix_values[order]
        normalized_weights = normalized_weights[order]
        normalized_values = normalized_values[order]
        self._eval_nodes = nodes[~infinite]
        self._infinity = infinity

        if self.form == 'bary-B':
            self._eval_values = eval_values
            if side == 'right':
                # transpose (without conjugation) to use the left form
                self._eval_values = self._eval_values.swapaxes(1, 2)
                normalized_weights = normalized_weights.swapaxes(1, 2)
                normalized_values = normalized_values.swapaxes(1, 2)

            # store column-major blocks, such that the reshapes in evaluate_bary_b are views
            normalized_weights = np.ascontiguousarray(normalized_weights.swapaxes(1, 2))
            self._eval_weights = normalized_weights.reshape(n, k, k).swapaxes(1, 2)
            weighted_values = self._eval_weights @ normalized_values
            weighted_values = np.ascontiguousarray(weighted_values.swapaxes(1, 2))
            self._eval_weighted_values = weighted_values.reshape(n, -1, k).swapaxes(1, 2)
        else:
            self._eval_weights = normalized_weights
            self._eval_values = eval_values.reshape(n, -1)
            normalized_values = np.ascontiguousarray(normalized_values).reshape(n, -1)
            if p == m == 1:
                self._eval_values = self._eval_values[:, 0]
                normalized_values = normalized_values[:, 0]

            # do not cache the products if some of them underflow
            try:
                with np.errstate(under='raise'):
                    multipliers = self._eval_weights if p == m == 1 else self._eval_weights[:, None]
                    self._eval_weighted_values = multipliers * normalized_values
            except FloatingPointError:
                self._eval_weighted_values = None

        for array in self.__dict__.values():
            if isinstance(array, np.ndarray):
                array.flags.writeable = False

    def __add__(self, other):
        if (isinstance(other, BarycentricRationalTransferFunction)
                and self.side == other.side
                and np.array_equal(self.nodes, other.nodes)
                and np.array_equal(self.weights, other.weights)):
            assert self.sampling_time == other.sampling_time
            assert self.dim_input == other.dim_input
            assert self.dim_output == other.dim_output
            return self.with_(values=(self._matrix_values + other._matrix_values).reshape(self.values.shape))
        return super().__add__(other)

    __radd__ = __add__

    def __neg__(self):
        return self.with_(values=-self.values)

    @property
    def is_strictly_proper(self):
        r"""Whether :math:`H(\infty) = 0` due to a zero value at an infinite node.

        Without a node at infinity, this is `False`, even if :math:`H(\infty) = 0`.
        """
        infinite = np.isinf(self.nodes)
        return bool(infinite.any() and np.all(self.values[infinite] == 0))

    @property
    def numerator(self):
        r"""The numerator as a |PoleResidueTransferFunction|.

        The residues are :math:`w_i F_i`, :math:`W_i F_i` (left form) or :math:`F_i W_i`
        (right form). The feedthrough term is the corresponding term of the node at
        infinity, if there is one.
        """
        if self.weights.ndim == 1:
            p, m = self._matrix_values.shape[1:]
            size = min(p, m)
            weighted_identity = self.weights[:, None, None] * np.eye(size, dtype=self.weights.dtype)
            if m <= p:
                left, right = self._matrix_values, weighted_identity
            else:
                left, right = weighted_identity, self._matrix_values
        elif self.side == 'left':
            left, right = self.weights, self._matrix_values
        else:
            left, right = self._matrix_values, self.weights
        return self._pole_residue_sum(left, right, 'numerator')

    @property
    def denominator(self):
        r"""The denominator as a |PoleResidueTransferFunction|.

        The residues are the weights :math:`w_i` (SISO) or :math:`W_i`. The feedthrough
        term is the weight of the node at infinity, if there is one.
        """
        residues = self.weights[:, None, None] if self.weights.ndim == 1 else self.weights
        identity = np.broadcast_to(np.eye(residues.shape[1], dtype=residues.dtype), residues.shape)
        return self._pole_residue_sum(residues, identity, 'denominator')

    def _pole_residue_sum(self, left, right, suffix):
        """|PoleResidueTransferFunction| with residues `left[i] @ right[i]`."""
        finite = np.isfinite(self.nodes)
        D = None if finite.all() else left[~finite][0] @ right[~finite][0]
        left, right = left[finite], right[finite]
        n, p, k = left.shape
        # use the rank-one factors of left[i] @ right[i] instead of forming the products
        poles = np.repeat(self.nodes[finite], k)
        b = right.reshape(n * k, -1)
        c = left.swapaxes(1, 2).reshape(n * k, p)
        return PoleResidueTransferFunction(poles, b, c, D=D, sampling_time=self.sampling_time,
                                           name=f'{self.name}_{suffix}')

    def __setstate__(self, state):
        # unpickled NumPy arrays are writeable
        self.__dict__.update(state)
        for array in self.__dict__.values():
            if isinstance(array, np.ndarray):
                array.flags.writeable = False

    def _evaluate(self, s):
        return self._eval(s)

    def _evaluate_derivative(self, s):
        return self._eval(s, derivative=True)

    def _eval(self, s, derivative=False):
        if self.form == 'bary-B':
            value = evaluate_bary_b(s, self._eval_nodes, self._eval_values, self._eval_weights,
                                    weighted_values=self._eval_weighted_values, value_scale=self._value_scale,
                                    derivative=derivative, infinity=self._infinity)
            return value if self.side == 'left' else value.T
        value = evaluate_bary_a(s, self._eval_nodes, self._eval_values, self._eval_weights,
                                weighted_values=self._eval_weighted_values, value_scale=self._value_scale,
                                derivative=derivative, infinity=self._infinity)
        return value.reshape(self._matrix_values.shape[1:])
