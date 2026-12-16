# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Interface for |Operators|."""

from typing import Any, Literal, cast, overload

import numpy as np

from pymor.core.base import abstractmethod
from pymor.core.defaults import defaults
from pymor.core.exceptions import LinAlgError
from pymor.core.typing import Complex, Integer
from pymor.parameters.base import Mu, ParametricObject
from pymor.parameters.functionals import ParameterFunctional
from pymor.solvers.interface import Solver
from pymor.vectorarrays.interface import VectorArray, VectorSpace
from pymor.vectorarrays.numpy import NumpyVectorArray, NumpyVectorSpace


class Operator[R: VectorArray, S: VectorArray](ParametricObject):
    """Interface for |Parameter| dependent discrete operators.

    An operator in pyMOR is simply a mapping which for any given
    |parameter values| maps vectors from its `source` |VectorSpace|
    to vectors in its `range` |VectorSpace|.

    Note that there is no special distinction between functionals
    and operators in pyMOR. A functional is simply an operator with
    |NumpyVectorSpace| `(1)` as its `range` |VectorSpace|.
    """

    # override NumPy binary operations and ufuncs
    __array_priority__ = 100.0
    __array_ufunc__ = None

    linear: bool
    """`True` if the operator is linear."""

    # Subclasses may narrow the types of source and range (e.g. to NumpyVectorSpace), which is
    # safe as Operators are immutable. See [tool.pyrefly.errors] in pyproject.toml.
    source: VectorSpace[S]
    """The source |VectorSpace|."""

    range: VectorSpace[R]
    """The range |VectorSpace|."""

    solver: Solver | None = None
    """The |Solver| to use for `apply_inverse` and `apply_inverse_adjoint`."""

    @property
    def H(self) -> 'Operator[S, R]':
        """Adjoint |Operator|.

        It holds that ::

            self.H.apply(V, mu) == self.apply_adjoint(V, mu)

        for all `V`, `mu`.

        If the operator has a |Solver|, the adjoint operator will be equipped
        with its :attr:`~pymor.solvers.interface.Solver.adjoint_solver`.
        """
        from pymor.operators.constructions import AdjointOperator
        return AdjointOperator(self, solver=self._adjoint_solver)

    @abstractmethod
    def apply(self, U: S, mu: Mu | None = None) -> R:
        """Apply the operator to a |VectorArray|.

        Parameters
        ----------
        U
            |VectorArray| of vectors to which the operator is applied.
        mu
            The |parameter values| for which to evaluate the operator.

        Returns
        -------
        V
            |VectorArray| of the operator evaluations.
        """
        pass

    def apply2(self, V: R, U: S, mu: Mu | None = None) -> np.ndarray:
        """Treat the operator as a 2-form and apply it to V and U.

        This method is usually implemented as ``V.inner(self.apply(U))``.
        In particular, if the operator is a linear operator given by multiplication
        with a matrix M, then `apply2` is given as::

            op.apply2(V, U) = V^T*M*U.

        In the case of complex numbers, note that `apply2` is anti-linear in the
        first variable by definition of `inner`.

        Parameters
        ----------
        V
            |VectorArray| of the left arguments V.
        U
            |VectorArray| of the right arguments U.
        mu
            The |parameter values| for which to evaluate the operator.

        Returns
        -------
        result
            A |NumPy array| with shape `(len(V), len(U))` containing the 2-form
            evaluations.
        """
        assert self.parameters.assert_compatible(mu)
        assert isinstance(V, VectorArray)
        assert isinstance(U, VectorArray)
        AU = self.apply(U, mu=mu)
        return V.inner(AU)

    def pairwise_apply2(self, V: R, U: S, mu: Mu | None = None) -> np.ndarray:
        """Treat the operator as a 2-form and apply it to V and U in pairs.

        This method is usually implemented as ``V.pairwise_inner(self.apply(U))``.
        In particular, if the operator is a linear operator given by multiplication
        with a matrix M, then `apply2` is given as::

            op.apply2(V, U)[i] = V[i]^T*M*U[i].

        In the case of complex numbers, note that `pairwise_apply2` is anti-linear in the
        first variable by definition of `pairwise_inner`.


        Parameters
        ----------
        V
            |VectorArray| of the left arguments V.
        U
            |VectorArray| of the right arguments U.
        mu
            The |parameter values| for which to evaluate the operator.

        Returns
        -------
        result
            A |NumPy array| with shape `(len(V),) == (len(U),)` containing
            the 2-form evaluations.
        """
        assert self.parameters.assert_compatible(mu)
        assert isinstance(V, VectorArray)
        assert isinstance(U, VectorArray)
        assert len(U) == len(V)
        AU = self.apply(U, mu=mu)
        return V.pairwise_inner(AU)

    def apply_adjoint(self, V: R, mu: Mu | None = None) -> S:
        """Apply the adjoint operator.

        For any given linear |Operator| `op`, |parameter values| `mu` and
        |VectorArrays| `U`, `V` in the
        :attr:`~pymor.operators.interface.Operator.source` resp.
        :attr:`~pymor.operators.interface.Operator.range` we have::

            op.apply_adjoint(V, mu).dot(U) == V.inner(op.apply(U, mu))

        Thus, when `op` is represented by a matrix `M`, `apply_adjoint` is
        given by left-multiplication of (the complex conjugate of) `M` with `V`.

        Parameters
        ----------
        V
            |VectorArray| of vectors to which the adjoint operator is applied.
        mu
            The |parameter values| for which to apply the adjoint operator.

        Returns
        -------
        U
            |VectorArray| of the adjoint operator evaluations.
        """
        del V, mu  # unused
        if self.linear:
            raise NotImplementedError
        else:
            raise LinAlgError('Operator not linear.')

    @overload
    def apply_inverse(self, V: R, mu: Mu | None = None, initial_guess: S | None = None,
                      return_info: Literal[False] = False, solver: Solver | None = None) -> S: ...

    @overload
    def apply_inverse(self, V: R, mu: Mu | None = None, initial_guess: S | None = None, *,
                      return_info: Literal[True], solver: Solver | None = None) -> tuple[S, dict[str, Any]]: ...

    @overload
    def apply_inverse(self, V: R, mu: Mu | None = None, initial_guess: S | None = None,
                      return_info: bool = False, solver: Solver | None = None) -> S | tuple[S, dict[str, Any]]: ...

    def apply_inverse(self, V: R, mu: Mu | None = None, initial_guess: S | None = None,
                      return_info: bool = False, solver: Solver | None = None) -> S | tuple[S, dict[str, Any]]:
        """Apply the inverse operator.

        Parameters
        ----------
        V
            |VectorArray| of vectors to which the inverse operator is applied.
        mu
            The |parameter values| for which to evaluate the inverse operator.
        initial_guess
            |VectorArray| with the same length as `V` containing initial guesses
            for the solution.  Some implementations of `apply_inverse` may
            ignore this parameter.  If `None` a solver-dependent default is used.
        return_info
            If `True`, return a dict with additional information on the solution
            process (runtime, iterations, residuals, etc.) as a second return value.
        solver
            If not `None`, use this |Solver| for computing the solution.

        Returns
        -------
        U
            |VectorArray| containing the inverse operator evaluations.
        info
            Dict with additional information. Only returned when `return_info` is
            `True`.

        Raises
        ------
        InversionError
            The operator could not be inverted.
        """
        from pymor.solvers.default import DefaultSolver
        solver = solver or self.solver or DefaultSolver()
        return solver.solve(self, V, mu=mu, initial_guess=initial_guess, return_info=return_info)

    @overload
    def apply_inverse_adjoint(self, U: S, mu: Mu | None = None, initial_guess: R | None = None,
                              return_info: Literal[False] = False, solver: Solver | None = None) -> R: ...

    @overload
    def apply_inverse_adjoint(self, U: S, mu: Mu | None = None, initial_guess: R | None = None, *,
                              return_info: Literal[True], solver: Solver | None = None) -> tuple[R, dict[str, Any]]: ...

    @overload
    def apply_inverse_adjoint(self, U: S, mu: Mu | None = None, initial_guess: R | None = None,
                              return_info: bool = False,
                              solver: Solver | None = None) -> R | tuple[R, dict[str, Any]]: ...

    def apply_inverse_adjoint(self, U: S, mu: Mu | None = None, initial_guess: R | None = None,
                              return_info: bool = False, solver: Solver | None = None) -> R | tuple[R, dict[str, Any]]:
        """Apply the inverse adjoint operator.

        Parameters
        ----------
        U
            |VectorArray| of vectors to which the inverse adjoint operator is applied.
        mu
            The |parameter values| for which to evaluate the inverse adjoint operator.
        initial_guess
            |VectorArray| with the same length as `U` containing initial guesses
            for the solution.  Some implementations of `apply_inverse_adjoint` may
            ignore this parameter.  If `None` a solver-dependent default is used.
        return_info
            If `True`, return a dict with additional information on the solution
            process (runtime, iterations, residuals, etc.) as a second return value.
        solver
            If not `None`, use this |Solver| for computing the solution.

        Returns
        -------
        V
            |VectorArray| containing the inverse adjoint operator evaluations.
        info
            Dict with additional information. Only returned when `return_info` is
            `True`.

        Raises
        ------
        InversionError
            The operator could not be inverted.
        """
        from pymor.solvers.default import DefaultSolver
        solver = solver or self.solver or DefaultSolver()
        return solver.solve_adjoint(self, U, mu=mu, initial_guess=initial_guess, return_info=return_info)

    def _apply_inverse(self, V: R, mu: Mu | None, initial_guess: S | None) -> tuple[S, dict[str, Any]]:
        """Default implementation for :meth:`~Operator.apply_inverse`.

        This method is called by :class:`~pymor.solvers.default.DefaultSolver`.
        Can be overridden by selecting another |Solver| for the operator.
        """
        raise NotImplementedError

    def _apply_inverse_adjoint(self, U: S, mu: Mu | None, initial_guess: R | None) -> tuple[R, dict[str, Any]]:
        """Default implementation for :meth:`~Operator.apply_inverse_adjoint`.

        This method is called by :class:`~pymor.solvers.default.DefaultSolver`.
        Can be overridden by selecting another |Solver| for the operator.
        """
        raise NotImplementedError

    def jacobian(self, U: S, mu: Mu | None = None) -> 'Operator[R, S]':
        """Return the operator's Jacobian as a new |Operator|.

        If the operator has a |Solver|, the Jacobian |Operator| will be equipped
        with the solver's :attr:`~pymor.solvers.interface.Solver.jacobian_solver`.

        Parameters
        ----------
        U
            Length 1 |VectorArray| containing the vector for which to compute
            the Jacobian.
        mu
            The |parameter values| for which to compute the Jacobian.

        Returns
        -------
        jacobian
            Linear |Operator| representing the Jacobian.
        """
        del U  # unused
        if self.linear:
            if self.parametric:
                return self.assemble(mu)
            else:
                return self
        else:
            raise NotImplementedError

    def d_mu(self, parameter: str, index: Integer = 0) -> 'Operator[R, S]':
        """Return the operator's derivative with respect to a given parameter.

        If the operator has a |Solver|, the derivative |Operator| will be equipped
        with the same |Solver|.

        Parameters
        ----------
        parameter
            The parameter w.r.t. which to return the derivative.
        index
            Index of the parameter's component w.r.t which to return the derivative.

        Returns
        -------
        derivative
            New |Operator| representing the partial derivative.
        """
        del index  # unused
        if parameter in self.parameters:
            raise NotImplementedError
        else:
            from pymor.operators.constructions import ZeroOperator
            return ZeroOperator(self.range, self.source)

    def as_range_array(self, mu: Mu | None = None) -> R:
        """Return a |VectorArray| representation of the operator in its range space.

        In the case of a linear operator with |NumpyVectorSpace| as
        :attr:`~pymor.operators.interface.Operator.source`, this method returns
        for given |parameter values| `mu` a |VectorArray| `V` in the operator's
        :attr:`~pymor.operators.interface.Operator.range`,
        such that ::

            V.lincomb(U.to_numpy()) == self.apply(U, mu)

        for all |VectorArrays| `U`.

        Parameters
        ----------
        mu
            The |parameter values| for which to return the |VectorArray|
            representation.

        Returns
        -------
        V
            The |VectorArray| defined above.
        """
        assert isinstance(self.source, NumpyVectorSpace)
        assert self.linear
        assert self.source.dim <= as_array_max_length()
        # pyrefly loses S when narrowing (from_numpy is a classinstancemethod), mypy always does
        return self.apply(cast(S, self.source.from_numpy(np.eye(self.source.dim))), mu=mu)

    def as_source_array(self, mu: Mu | None = None) -> S:
        """Return a |VectorArray| representation of the operator in its source space.

        In the case of a linear operator with |NumpyVectorSpace| as
        :attr:`~pymor.operators.interface.Operator.range`, this method returns
        for given |parameter values| `mu` a |VectorArray| `V` in the operator's
        :attr:`~pymor.operators.interface.Operator.source`,
        such that ::

            self.range.make_array(V.inner(U)) == self.apply(U, mu)

        for all |VectorArrays| `U`.

        Parameters
        ----------
        mu
            The |parameter values| for which to return the |VectorArray|
            representation.

        Returns
        -------
        V
            The |VectorArray| defined above.
        """
        assert isinstance(self.range, NumpyVectorSpace)
        assert self.linear
        assert self.range.dim <= as_array_max_length()
        # pyrefly loses R when narrowing (from_numpy is a classinstancemethod), mypy always does
        return self.apply_adjoint(cast(R, self.range.from_numpy(np.eye(self.range.dim))), mu=mu)

    def as_vector(self, mu: Mu | None = None) -> R | S:
        """Return a vector representation of a linear functional or vector operator.

        Depending on the operator's
        :attr:`~pymor.operators.interface.Operator.source` and
        :attr:`~pymor.operators.interface.Operator.range`, this method is
        equivalent to calling
        :meth:`~pymor.operators.interface.Operator.as_range_array` or
        :meth:`~pymor.operators.interface.Operator.as_source_array`
        respectively. The resulting |VectorArray| is required to have length 1.

        Parameters
        ----------
        mu
            The |parameter values| for which to return the vector representation.

        Returns
        -------
        V
            |VectorArray| of length 1 containing the vector representation.
        """
        if not self.linear:
            raise TypeError('This nonlinear operator does not represent a vector or linear functional.')
        if self.source.is_scalar:
            return self.as_range_array(mu)
        elif self.range.is_scalar:
            return self.as_source_array(mu)
        else:
            raise TypeError('This operator does not represent a vector or linear functional.')

    def assemble(self, mu: Mu | None = None) -> 'Operator[R, S]':
        """Assemble the operator for given |parameter values|.

        The result of the method strongly depends on the given operator.
        For instance, a matrix-based operator will assemble its matrix, a |LincombOperator|
        will try to form the linear combination of its operators, whereas an arbitrary
        operator might simply return a
        :class:`~pymor.operators.constructions.FixedParameterOperator`.
        The only assured property of the assembled operator is that it no longer
        depends on a |Parameter|.

        If the operator has a |Solver|, the assembled |Operator| will be equipped
        with the same |Solver|.

        Parameters
        ----------
        mu
            The |parameter values| for which to assemble the operator.

        Returns
        -------
        op
            Parameter-independent, assembled |Operator|.
        """
        if self.parametric:
            from pymor.operators.constructions import FixedParameterOperator

            return FixedParameterOperator(self, mu=mu, solver=self.solver, name=self.name)
        else:
            return self

    def _assemble_lincomb(self, operators: 'list[Operator[R, S]]', coefficients: list[Complex],
                          identity_shift: Complex = 0., name: str | None = None) -> 'Operator[R, S] | None':
        r"""Try to assemble a linear combination of the given operators.

        Returns a new |Operator| which represents the sum

        .. math::

            \sum_{i=1}^N c_i O_i + sI,

        where :math:`O_i` are |Operators|, :math:`c_i`, :math:`s` scalar coefficients and
        :math:`I` the identity.

        This method is called in the :meth:`assemble` method of |LincombOperator| on
        the first of its operators. If an assembly of the given linear combination
        is possible, e.g. the linear combination of the system matrices of the
        operators can be formed, then the assembled operator is returned.
        Otherwise, the method returns `None` to indicate that assembly is not possible.

        Parameters
        ----------
        operators
            List of |Operators| :math:`O_i` whose linear combination is formed.
        coefficients
            List of the corresponding linear coefficients :math:`c_i`.
        identity_shift
            The coefficient :math:`s`.
        name
            Name of the assembled operator.

        Returns
        -------
        op
            The assembled |Operator| if assembly is possible, otherwise `None`.
        """
        del operators, coefficients, identity_shift, name  # unused
        return None

    def restricted(self, dofs: np.ndarray) -> 'tuple[Operator[NumpyVectorArray, NumpyVectorArray], np.ndarray]':
        """Restrict the operator range to a given set of degrees of freedom.

        This method returns a restricted version `restricted_op` of the
        operator along with an array `source_dofs` such that for any
        |VectorArray| `U` in `self.source` the following is true::

            self.apply(U, mu).dofs(dofs)
                == restricted_op.apply(restricted_op.source.from_numpy(U.dofs(source_dofs))
                                       mu).to_numpy()

        Such an operator is mainly useful for
        :class:`empirical interpolation <pymor.operators.ei.EmpiricalInterpolatedOperator>`
        where the evaluation of the original operator only needs to be known
        for few selected degrees of freedom. If the operator has a small
        stencil, only few `source_dofs` will be needed to evaluate the
        restricted operator which can make its evaluation very fast
        compared to evaluating the original operator.

        Parameters
        ----------
        dofs
            One-dimensional |NumPy array| of degrees of freedom in the operator
            :attr:`~pymor.operators.interface.Operator.range` to which to
            restrict.

        Returns
        -------
        restricted_op
            The restricted operator as defined above. The operator will have
            |NumpyVectorSpace| `(len(source_dofs))` as
            :attr:`~pymor.operators.interface.Operator.source` and
            |NumpyVectorSpace| `(len(dofs))` as
            :attr:`~pymor.operators.interface.Operator.range`.
        source_dofs
            One-dimensional |NumPy array| of source degrees of freedom as
            defined above.
        """
        raise NotImplementedError

    def _add_sub(self, other: 'Operator[R, S]', sign: float) -> 'Operator[R, S]':
        if not isinstance(other, Operator):
            return NotImplemented
        from pymor.operators.constructions import LincombOperator
        if self.name is not None or not isinstance(self, LincombOperator):
            if other.name is None and isinstance(other, LincombOperator):
                operators = (self,) + other.operators
                coefficients = (1.,) + (other.coefficients if sign == 1. else tuple(-c for c in other.coefficients))
            else:
                operators, coefficients = (self, other), (1., sign)
        elif other.name is None and isinstance(other, LincombOperator):
            operators = self.operators + other.operators
            coefficients = self.coefficients + (other.coefficients if sign == 1.
                                                else tuple(-c for c in other.coefficients))
        else:
            operators, coefficients = self.operators + (other,), self.coefficients + (sign,)

        return LincombOperator(operators, coefficients)

    def _radd_sub(self, other: 'Operator[R, S] | Complex', sign: float) -> 'Operator[R, S]':
        del sign  # unused
        if other == 0:
            return self
        assert not isinstance(other, Operator)  # this is always handled by _add_sub
        return NotImplemented

    def __add__(self, other: 'Operator[R, S]') -> 'Operator[R, S]':
        return self._add_sub(other, 1.)

    def __sub__(self, other: 'Operator[R, S]') -> 'Operator[R, S]':
        return self._add_sub(other, -1.)

    def __radd__(self, other: Complex) -> 'Operator[R, S]':
        # only called for non-operators (e.g., 0 in sum()), operators are handled by __add__
        return self._radd_sub(other, 1.)

    def __rsub__(self, other: Complex) -> 'Operator[R, S]':
        return self._radd_sub(other, -1.)

    def __mul__(self, other: Complex | ParameterFunctional) -> 'Operator[R, S]':
        assert isinstance(other, Complex | ParameterFunctional)
        from pymor.operators.constructions import LincombOperator
        if self.name is not None or not isinstance(self, LincombOperator):
            return LincombOperator((self,), (other,))
        else:
            return self.with_(coefficients=tuple(c * other for c in self.coefficients))

    def __rmul__(self, other: Complex | ParameterFunctional) -> 'Operator[R, S]':
        return self * other

    def __matmul__[S2: VectorArray](self, other: 'Operator[S, S2]') -> 'Operator[R, S2]':
        """Concatenation of two operators."""
        if not isinstance(other, Operator):
            return NotImplemented
        from pymor.operators.constructions import ConcatenationOperator
        if isinstance(other, ConcatenationOperator):
            return NotImplemented
        else:
            return ConcatenationOperator((self, other))

    def __neg__(self) -> 'Operator[R, S]':
        return self * (-1.)

    def __str__(self) -> str:
        return (f'{self.name}: R^{self.source.dim} --> R^{self.range.dim}  '
                f'(parameters: {self.parameters}, class: {self.__class__.__name__})')

    @property
    def _adjoint_solver(self) -> Solver | None:
        return getattr(self.solver, 'adjoint_solver', None)

    @property
    def _jacobian_solver(self) -> Solver | None:
        return getattr(self.solver, 'jacobian_solver', None)


@defaults('value')
def as_array_max_length(value=100) -> int:
    return value
