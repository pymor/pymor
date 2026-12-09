# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""|Parameter|-dependent analytical functions."""

from numbers import Number

import numpy as np
from scipy.linalg import solve, solve_triangular

from pymor.analyticalproblems.expressions import parse_expression
from pymor.core.base import abstractmethod
from pymor.core.config import config
from pymor.parameters.base import Mu, ParametricObject
from pymor.parameters.functionals import ParameterFunctional
from pymor.tools.random import get_rng


class Function(ParametricObject):
    r"""Interface for |Parameter| dependent analytical functions.

    Every |Function| is a map of the form

    .. math::

        f(\mu)\colon \Omega \subseteq \mathbb{R}^d \to \mathbb{R}^{\mathtt{shape\_range}}

    The returned values are |NumPy arrays| of arbitrary (but fixed)
    shape. Note that NumPy distinguishes between one-dimensional
    arrays of length 1 (with shape `(1,)`) and zero-dimensional
    scalar arrays (with shape `()`). In pyMOR, we usually
    expect scalar-valued functions to have `shape_range == ()`.

    While the function might raise an error if it is evaluated
    for an argument not in the domain :math:`\Omega`, the exact behavior is left
    undefined.

    Functions are vectorized in the sense, that if `x.ndim == k`, then

    .. math::

        f(x, \mu)[i_0, i_1, \ldots, i_{k-2}] = f(x[i_0, i_1, \ldots, i_{k-2}], \mu).

    In particular, `f(x, mu).shape == x.shape[:-1] + shape_range`.
    """

    dim_domain: int
    """The dimension :math:`d > 0`."""

    shape_range: tuple[int, ...]
    """The shape of the function values."""

    @abstractmethod
    def evaluate(self, x, mu=None):
        """Evaluate the function for given argument `x` and |parameter values| `mu`."""
        pass

    def __call__(self, x, mu=None):
        """Shorthand for :meth:`~Function.evaluate`."""
        return self.evaluate(x, mu)

    def to_fenics(self, mesh):
        """Convert to ufl expression over dolfin mesh.

        Parameters
        ----------
        mesh
            The dolfin mesh object.

        Returns
        -------
        coeffs
            |NumPy array| of shape `self.shape_range` where each entry is an ufl
            expression.
        params
            Dict mapping parameter names to lists of dolfin `Constants` which are
            used in the ufl expressions for the corresponding parameter values.
        """
        raise NotImplementedError(f'Conversion to UFL expression not implemented for {type(self).__name__}')

    def _add_sub(self, other, sign):
        if isinstance(other, Number) and other == 0:
            return self
        elif not isinstance(other, Function):
            other = np.array(other)
            assert other.shape == self.shape_range
            if np.all(other == 0.):
                return self
            other = ConstantFunction(other, dim_domain=self.dim_domain)

        if self.name is not None or not isinstance(self, LincombFunction):
            if other.name is None and isinstance(other, LincombFunction):
                functions = (self,) + other.functions
                coefficients = (1.,) + (other.coefficients if sign == 1. else tuple(-c for c in other.coefficients))
            else:
                functions, coefficients = (self, other), (1., sign)
        elif other.name is None and isinstance(other, LincombFunction):
            functions = self.functions + other.functions
            coefficients = self.coefficients + (other.coefficients if sign == 1.
                                                else tuple(-c for c in other.coefficients))
        else:
            functions, coefficients = self.functions + (other,), self.coefficients + (sign,)

        return LincombFunction(functions, coefficients)

    def _radd_sub(self, other, sign):
        assert not isinstance(other, Function)  # handled by __add__/__sub__
        if isinstance(other, Number) and other == 0:
            return self

        other = np.array(other)
        assert other.shape == self.shape_range
        if np.all(other == 0.):
            return self
        other = ConstantFunction(other, dim_domain=self.dim_domain)

        if self.name is not None or not isinstance(self, LincombFunction):
            functions, coefficients = (other, self), (1., sign)
        else:
            functions = (other,) + self.functions
            coefficients = (1.,) + (self.coefficients if sign == 1. else tuple(-c for c in self.coefficients))

        return LincombFunction(functions, coefficients)

    def __add__(self, other):
        return self._add_sub(other, 1.)

    def __sub__(self, other):
        return self._add_sub(other, -1.)

    def __radd__(self, other):
        return self._radd_sub(other, 1.)

    def __rsub__(self, other):
        return self._radd_sub(other, -1.)

    def __mul__(self, other):
        if not isinstance(other, Number | ParameterFunctional | Function):
            return NotImplemented
        if isinstance(other, Number | ParameterFunctional):
            return LincombFunction([self], [other])
        if self.name is not None or not isinstance(self, ProductFunction):
            if isinstance(other, ProductFunction) and other.name is None:
                return other.with_(functions=other.functions + [self])
            else:
                return ProductFunction([self, other])
        elif isinstance(other, ProductFunction) and other.name is None:
            functions = self.functions + other.functions
            return ProductFunction(functions)
        else:
            return self.with_(functions=self.functions + [other])

    __rmul__ = __mul__

    def __neg__(self):
        return LincombFunction([self], [-1.])


class ConstantFunction(Function):
    r"""A constant |Function|.

    Defined as

    .. math::

        f\colon \mathbb{R}^d \to \mathbb{R}^{\mathtt{shape}(c)}, \quad f(x) = c.

    Parameters
    ----------
    value
        The constant :math:`c`.
    dim_domain
        The dimension :math:`d`.
    name
        The name of the function.
    """

    def __init__(self, value=np.array(1.0), dim_domain=1, name=None):
        assert dim_domain > 0
        assert isinstance(value, Number | np.ndarray)
        value = np.array(value)

        self.value = value
        self.dim_domain = dim_domain
        self.name = name

        self.shape_range = value.shape

    def __str__(self):
        return f'{self.name}: x -> {self.value}'

    def evaluate(self, x, mu=None):
        x = np.asarray(x)
        if x.ndim == 0:
            x = x.reshape((1,))
        assert x.ndim > 0
        assert x.shape[-1] == self.dim_domain
        if x.ndim == 1:
            return np.array(self.value)
        else:
            return np.tile(self.value, x.shape[:-1] + (1,) * len(self.shape_range))

    def to_fenics(self, mesh):
        config.require('FENICS')
        from dolfin import Constant
        return np.vectorize(Constant)(self.value), {}


class GenericFunction(Function):
    """Wrapper making an arbitrary Python function between |NumPy arrays| a proper |Function|.

    Note that a :class:`GenericFunction` can only be :mod:`pickled <pymor.core.pickle>`
    if the function it is wrapping can be pickled (cf. :func:`~pymor.core.pickle.dumps_function`).
    For this reason, it is usually preferable to use :class:`ExpressionFunction`
    instead of :class:`GenericFunction`.

    Parameters
    ----------
    mapping
        The function to wrap. If `parameters` is `None`, the function is of
        the form `mapping(x)`. If `parameters` is not `None`, the function has
        to have the signature `mapping(x, mu)`. Moreover, the function is expected
        to be vectorized, i.e.::

            mapping(x).shape == x.shape[:-1] + shape_range.

    dim_domain
        The dimension of the domain.
    shape_range
        The shape of the values returned by the mapping.
    parameters
        The |Parameters| the mapping accepts.
    name
        The name of the function.
    """

    def __init__(self, mapping, dim_domain=1, shape_range=(), parameters={}, name=None):
        assert dim_domain > 0
        assert isinstance(shape_range, Number | tuple)
        if not isinstance(shape_range, tuple):
            shape_range = (shape_range,)
        self.parameters_own = parameters

        self.mapping = mapping
        self.dim_domain = dim_domain
        self.shape_range = shape_range
        self.parameters = parameters
        self.name = name

    def __str__(self):
        return f'{self.name}: x -> {self.mapping}'

    def evaluate(self, x, mu=None):
        assert self.parameters.assert_compatible(mu)
        x = np.asarray(x)
        if x.ndim == 0:
            x = x.reshape((1,))
        assert x.ndim > 0
        assert x.shape[-1] == self.dim_domain

        if self.parametric:
            v = self.mapping(x, mu=mu)
        else:
            v = self.mapping(x)

        if v.shape != x.shape[:-1] + self.shape_range:
            assert v.shape[:len(x.shape) - 1] == x.shape[:-1]
            v = v.reshape(x.shape[:-1] + self.shape_range)

        return v


class SymbolicExpressionFunction(GenericFunction):
    """Turns a symbolic expression into a |Function|.

    Parameters
    ----------
    expression
        The :class:`pymor.analyticalproblems.expressions.Expression`.
    dim_domain
        The dimension of the domain.
    variable
        Name of the input variable in the given expression.
    name
        The name of the function.
    """

    def __init__(self, expression_obj, dim_domain=1, variable='x', name=None):
        assert variable not in expression_obj.parameters or expression_obj.parameters[variable] == dim_domain
        params = {k: v for k, v in expression_obj.parameters.items() if k != variable}
        super().__init__(expression_obj.to_numpy([variable]), dim_domain, expression_obj.shape, params, name)
        self.expression_obj = expression_obj
        self.variable = variable

    def to_fenics(self, mesh):
        return self.expression_obj.to_fenics(mesh)

    def __reduce__(self):
        return (SymbolicExpressionFunction,
                (self.expression_obj, self.dim_domain, self.variable, self.name))

    def _cache_key_reduce(self):
        return (self.expression_obj, self.dim_domain, self.variable)

    def __str__(self):
        return f'{self.name}: {self.variable} -> {self.expression_obj}'


class ExpressionFunction(SymbolicExpressionFunction):
    """Turns a Python expression given as a string into a |Function|.

    Some |NumPy| arithmetic functions like 'sin', 'log', 'min' are supported.
    For a full list see the `functions` class attribute.

    .. warning::
       :func:`eval` is used to evaluate the given expression.
       Using this class with expression strings from untrusted sources will cause
       mayhem and destruction!

    Parameters
    ----------
    expression
        A Python expression of one variable and the `parameters`, given as a `str`.
    dim_domain
        The dimension of the domain.
    parameters
        The |Parameters| the expression accepts.
    values
        Dictionary of additional constants that can be used in `expression`
        with their corresponding value.
    variable
        Name of the input variable in the given expression.
    name
        The name of the function.
    """

    def __init__(self, expression, dim_domain=1, parameters={}, values={}, variable='x', name=None):
        params = parameters.copy()
        params[variable] = dim_domain
        expression_obj = parse_expression(expression, parameters=params, values=values)
        super().__init__(expression_obj, dim_domain, variable, name)

        self.expression = expression
        self.parameters = parameters
        self.values = values

    def __reduce__(self):
        return (ExpressionFunction,
                (self.expression, self.dim_domain, self.parameters, self.values, self.variable, self.name))

    def __str__(self):
        return f'{self.name}: {self.variable} -> {self.expression}'


class LincombFunction(Function):
    """A |Function| representing a linear combination of |Functions|.

    The linear coefficients can be provided either as scalars or as
    |ParameterFunctionals|.

    Parameters
    ----------
    functions
        List of |Functions| whose linear combination is formed.
    coefficients
        A list of linear coefficients. A linear coefficient can
        either be a fixed number or a |ParameterFunctional|.
    name
        Name of the function.
    """

    def __init__(self, functions, coefficients, name=None):
        assert len(functions) > 0
        assert len(functions) == len(coefficients)
        assert all(isinstance(f, Function) for f in functions)
        assert all(isinstance(c, ParameterFunctional | Number) for c in coefficients)
        assert all(f.dim_domain == functions[0].dim_domain for f in functions[1:])
        assert all(f.shape_range == functions[0].shape_range for f in functions[1:])
        functions = tuple(functions)
        coefficients = tuple(coefficients)

        self.functions = functions
        self.coefficients = coefficients
        self.name = name

        self.dim_domain = functions[0].dim_domain
        self.shape_range = functions[0].shape_range

    def evaluate_coefficients(self, mu):
        """Compute the linear coefficients for given |parameter values| `mu`."""
        assert self.parameters.assert_compatible(mu)
        return np.array([c.evaluate(mu) if hasattr(c, 'evaluate') else c for c in self.coefficients])

    def evaluate(self, x, mu=None):
        assert self.parameters.assert_compatible(mu)
        coeffs = self.evaluate_coefficients(mu)
        return sum(c * f(x, mu) for c, f in zip(coeffs, self.functions, strict=True))


class ProductFunction(Function):
    """A |Function| representing a product of |Functions|.

    Parameters
    ----------
    functions
        List of |Functions| whose product is formed.
    name
        Name of the function.
    """

    def __init__(self, functions, name=None):
        assert len(functions) > 0
        assert all(isinstance(f, Function) for f in functions)
        assert all(f.dim_domain == functions[0].dim_domain for f in functions[1:])
        assert all(f.shape_range == functions[0].shape_range for f in functions[1:])

        self.functions = functions
        self.name = name

        self.dim_domain = functions[0].dim_domain
        self.shape_range = functions[0].shape_range

    def evaluate(self, x, mu=None):
        assert self.parameters.assert_compatible(mu)
        return np.prod([f(x, mu) for f in self.functions], axis=0)


class TimeDiscreteFunction(Function):
    r"""A |Function| of time given by its values at discrete time points.

    Given time points :math:`t_0 < t_1 < \ldots < t_{n-1}` and values
    :math:`v_0, \ldots, v_{n-1}`, the function is defined on :math:`[t_0, t_{n-1}]` by
    interpolating the values. With `interpolation='linear'`, it is the piecewise linear
    interpolant

    .. math::

        f(t) = v_i + \frac{t - t_i}{t_{i+1} - t_i} (v_{i+1} - v_i), \qquad
            t_i \leq t \leq t_{i+1}.

    With `interpolation='constant'`, it is piecewise constant, holding each value
    until the next time point (zero-order hold)

    .. math::

        f(t) = v_i, \qquad t_i \leq t < t_{i+1}, \qquad f(t_{n-1}) = v_{n-1}.

    Evaluating the function outside of :math:`[t_0, t_{n-1}]` raises a :exc:`ValueError`.
    To account for round-off errors in the time points computed by time-stepping
    schemes, time points within
    :math:`\varepsilon = (t_{n-1} - t_0) \cdot \varepsilon_{\mathrm{mach}} \cdot n \cdot 10` of a
    given time point are treated as equal to it.

    A typical use case is to pass time series data as input to a |Model|::

        t = np.linspace(0, T, nt + 1)
        u = np.stack([np.sin(4 * t), np.sin(6 * t)], axis=1)  # shape (nt + 1, dim_input)
        y = fom.output(input=TimeDiscreteFunction(t, u))

    Parameters
    ----------
    times
        One-dimensional array of at least two strictly increasing time points.
    values
        |NumPy array| of shape `(len(times),) + shape_range` with the function
        values at the given time points. To be used as a |Model| input,
        `values` needs to have shape `(len(times), dim_input)`.
    interpolation
        Either `'linear'` or `'constant'`.
    name
        The name of the function.
    """

    dim_domain = 1

    def __init__(self, times, values, interpolation='linear', name=None):
        times = np.array(times, dtype=float)
        values = np.array(values)
        assert times.ndim == 1
        assert len(times) >= 2
        assert np.all(np.diff(times) > 0), 'times have to be strictly increasing'
        assert values.ndim >= 1
        assert len(values) == len(times)
        assert interpolation in ('linear', 'constant')

        self.times = times
        self.values = values
        self.interpolation = interpolation
        self.name = name

        self.shape_range = values.shape[1:]

    def _cache_key_reduce(self):
        return ('TimeDiscreteFunction', self.times, self.values, self.interpolation)

    def __str__(self):
        return f'{self.name}: t -> {self.interpolation} interpolation of values at {len(self.times)} time points'

    def evaluate(self, x, mu=None):
        x = np.asarray(x)
        if x.ndim == 0:
            x = x.reshape((1,))
        assert x.ndim > 0
        assert x.shape[-1] == 1
        t = x[..., 0]

        times, values = self.times, self.values
        eps = (times[-1] - times[0]) * np.finfo(np.float64).eps * len(times) * 10
        if np.any(t < times[0] - eps) or np.any(t > times[-1] + eps):
            raise ValueError(f'{type(self).__name__} evaluated outside of its time range '
                             f'[{times[0]}, {times[-1]}]')
        t = np.clip(t, times[0], times[-1])

        # index i of the interval [t_i, t_{i+1}] containing t, where time points within eps
        # of t_{i+1} are already assigned to the next interval
        i = np.searchsorted(times, t + eps, side='right') - 1
        if self.interpolation == 'constant':
            return values[i]

        i = np.minimum(i, len(times) - 2)
        weight = (t - times[i]) / (times[i+1] - times[i])
        weight = weight.reshape(weight.shape + (1,) * len(self.shape_range))
        return (1 - weight) * values[i] + weight * values[i+1]


class BitmapFunction(Function):
    """Define a piecewise constant 2D |Function| via a bitmap array.

    Parameters
    ----------
    bitmap
        2d |NumPy array| of the discrete function values.
    bounding_box
        Lower left and upper right coordinates of the domain of the function.
    """

    dim_domain = 2
    shape_range = ()

    def __init__(self, bitmap, bounding_box=None):
        assert isinstance(bitmap, np.ndarray)
        bounding_box = bounding_box or [[0., 0.], [1., 1.]]

        self.bitmap = bitmap
        self.bounding_box = bounding_box

        self.lower_left = np.array(bounding_box[0])
        self.size = np.array(bounding_box[1] - self.lower_left)

    @classmethod
    def from_file(cls, filename, bounding_box=None, range=None):
        """Create a |BitmapFunction| from a grayscale image file.

        Parameters
        ----------
        filename
            Path of the image representing the function.
        bounding_box
            Lower left and upper right coordinates of the domain of the function.
        range
            A pixel of value p is mapped to `(p / 255.) * range[1] + range[0]`.
        """
        range = range or [0., 1.]
        try:
            from PIL import Image
        except ImportError as e:
            raise ImportError("PIL is needed for loading images. Try 'pip install pillow'") from e
        img = Image.open(filename)
        if img.mode != 'L':
            cls._logger.warning('Image ' + filename + ' not in grayscale mode. Converting to grayscale.')
            img = img.convert('L')
        bitmap = np.array(img).T[:, ::-1]
        bitmap = bitmap * ((range[1] - range[0]) / 255.)  # copy to change dtype
        bitmap += range[0]
        return cls(bitmap, bounding_box=bounding_box)

    @classmethod
    def random(cls, shape=(1, 1), bounding_box=((0., 0.), (1., 1.)), range=(0., 1.)):
        """Create a random |BitmapFunction| with uniform distribution of values.

        Parameters
        ----------
        bounding_box
            Lower left and upper right coordinates of the domain of the function.
        range
            Tuple of minimum and maximum function values.
        """
        a, b = range[0], range[1]
        random_field = get_rng().uniform(a, b, np.prod(shape)).reshape(shape)
        return cls(random_field, bounding_box=bounding_box)

    def evaluate(self, x, mu=None):
        indices = np.maximum(np.floor((x - self.lower_left) * np.array(self.bitmap.shape) / self.size).astype(int), 0)
        F = self.bitmap[np.minimum(indices[..., 0], self.bitmap.shape[0] - 1),
                        np.minimum(indices[..., 1], self.bitmap.shape[1] - 1)]
        return F


class EmpiricalInterpolatedFunction(LincombFunction):
    """Empirically interpolated |Function|.

    Instantiated by :func:`~pymor.algorithms.ei.interpolate_function`.

    Parameters
    ----------
    function
        The |Function| to interpolate.
    interpolation_points
        |NumPy array| containing the coordinates at which the function
        is interpolated. Typically `X[dofs]` where `X` is the array of
        evaluation points used for snapshot data generation and `dofs`
        is returned by :func:`~pymor.algorithms.ei.ei_greedy`.
    interpolation_matrix
        The interpolation matrix corresponding to the selected interpolation
        basis vectors and `interpolation_points` as returned by
        :func:`pymor.algorithms.ei.ei_greedy`.
    triangular
        Whether or not `interpolation_matrix` is lower triangular with unit
        diagonal.
    snapshot_mus
        List of |parameter values| for which the snapshot data for
        :func:`pymor.algorithms.ei.ei_greedy` has been computed.
    snapshot_coefficients
        Matrix of linear coefficients s.t. the i-th interpolation basis vector
        is given by a linear combination of the functions corresponding to
        `snapshot_mus` with the i-th row of `snapshot_coefficients` as
        coefficients. Returned by :func:`~pymor.algorithms.ei.ei_greedy` as
        `data['coefficients']`.
    evaluation_points
        Optional |NumPy array| of coordinates at which the function has been
        evaluated to obtain the snapshot data. If the same evaluation points
        are used to evaluate :class:`EmpiricalInterpolatedFunction`, then
        re-evaluation of the snapshot data at the evaluation points can be
        avoided, when this argument is specified together with `basis_evaluations`.
    basis_evaluations
        Optional |NumPy array| of evaluations of the interpolation basis at
        `evaluation_points`. Corresponds to the `basis` return value of
        :func:`~pymor.algorithms.ei.ei_greedy`.
    """

    def __init__(self, function, interpolation_points, interpolation_matrix, triangular,
                 snapshot_mus, snapshot_coefficients,
                 evaluation_points=None, basis_evaluations=None,
                 name=None):

        assert isinstance(function, Function)
        if len(function.shape_range) > 0:
            raise NotImplementedError
        assert isinstance(interpolation_points, np.ndarray)
        assert interpolation_points.ndim == 2
        assert interpolation_points.shape[1] == function.dim_domain
        assert isinstance(interpolation_matrix, np.ndarray)
        assert interpolation_matrix.shape == (len(interpolation_points),) * 2
        assert all(isinstance(mu, Mu) for mu in snapshot_mus)
        assert isinstance(snapshot_coefficients, np.ndarray)
        assert snapshot_coefficients.shape == (len(snapshot_mus), len(interpolation_points))
        assert (evaluation_points is None) == (basis_evaluations is None)
        assert evaluation_points is None or isinstance(evaluation_points, np.ndarray) and \
            evaluation_points.ndim == 2 and evaluation_points.shape[1] == function.dim_domain
        assert basis_evaluations is None or isinstance(basis_evaluations, np.ndarray) and \
            basis_evaluations.shape == (len(evaluation_points), len(interpolation_points))

        self.function = function
        self.interpolation_points = interpolation_points
        self.interpolation_matrix = interpolation_matrix
        self.triangular = triangular
        self.snapshot_mus = snapshot_mus
        self.snapshot_coefficients = snapshot_coefficients
        self.evaluation_points = evaluation_points
        self.basis_evaluations = basis_evaluations
        self.name = name

        functions = [EmpiricalInterpolatedFunctionBasisFunction(self, i) for i in range(len(interpolation_points))]
        coefficients = [EmpiricalInterpolatedFunctionFunctional(self, i) for i in range(len(interpolation_points))]
        super().__init__(functions, coefficients)
        self._last_evaluation_points, self._last_basis_evaluations = evaluation_points, basis_evaluations
        if self._last_evaluation_points is not None:
            self._last_evaluation_points.flags.writeable = False
            self._last_basis_evaluations.flags.writeable = False
        self._last_mu = 'NONE'

    def _update_coefficients(self, mu):
        if mu is self._last_mu:
            return
        assert self.parameters.assert_compatible(mu)
        self._last_mu = mu
        fx = self.function.evaluate(self.interpolation_points, mu=mu)
        if self.triangular:
            self._last_interpolation_coefficients = solve_triangular(
                self.interpolation_matrix, fx, lower=True, unit_diagonal=True
            )
        else:
            self._last_interpolation_coefficients = solve(self.interpolation_matrix, fx)

    def _update_evaluation_points(self, x):
        if self._last_evaluation_points is not None and np.all(x == self._last_evaluation_points):
            return
        if self._last_evaluation_points is not None:
            self.logger.info('Evaluating function snapshots for new evaluation points.')
        x.flags.writeable = False
        self._last_evaluation_points = x
        snapshot_evaluations = np.array([self.function.evaluate(x, mu=mu) for mu in self.snapshot_mus])
        self._last_basis_evaluations = snapshot_evaluations @ self.snapshot_coefficients


class EmpiricalInterpolatedFunctionFunctional(ParameterFunctional):

    def __init__(self, interpolated_function, index):
        self.interpolated_function = interpolated_function
        self.index = index
        # we explicitly have to set the parameters since interpolation_points isn't initialized yet
        self.parameters = interpolated_function.function.parameters

    def evaluate(self, mu=None):
        self.interpolated_function._update_coefficients(mu)
        return self.interpolated_function._last_interpolation_coefficients[self.index]


class EmpiricalInterpolatedFunctionBasisFunction(Function):

    def __init__(self, interpolated_function, index):
        self.interpolated_function = interpolated_function
        self.index = index

        self.dim_domain = interpolated_function.function.dim_domain
        self.shape_range = interpolated_function.function.shape_range
        self.parameters = {}

    def evaluate(self, x, mu=None):
        self.interpolated_function._update_evaluation_points(x)
        return self.interpolated_function._last_basis_evaluations[:, self.index].copy()
