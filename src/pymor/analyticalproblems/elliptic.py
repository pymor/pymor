# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Stationary (elliptic) problem descriptions."""

import numpy as np

from pymor.parameters.base import ParameterSpace, ParametricObject
from pymor.tools.frozendict import FrozenDict


class StationaryProblem(ParametricObject):
    r"""Linear elliptic problem description.

    The problem consists in solving

    .. math::

        &-\nabla \cdot [d(x, \mu) \nabla u(x, \mu)] + \nabla \cdot [f_l(x, \mu) u(x, \mu)] \\
        &+ \nabla \cdot f_n(u(x, \mu), \mu) + c_l(x, \mu) u(x, \mu) + c_n(u(x, \mu), \mu)
            = g(x, \mu)

    for :math:`u`.

    Parameters
    ----------
    domain
        A |DomainDescription| of the domain the problem is posed on.
    rhs
        The |Function| :math:`g`. `rhs.dim_domain` has to agree with the
        dimension of `domain`, whereas `rhs.shape_range` has to be `()`.
    diffusion
        The |Function| :math:`d` with `shape_range` of either `()` or
        `(dim domain, dim domain)`.
    advection
        The |Function| :math:`f_l`, only depending on :math:`x`, with `shape_range` of
        `(dim domain,)`.
    nonlinear_advection
        The |Function| :math:`f_n`, only depending on :math:`u`, with `shape_range` of
        `(dim domain,)`.
    nonlinear_advection_derivative
        The derivative of :math:`f_n`, only depending on :math:`u`, with respect to :math:`u`.
    reaction
        The |Function| :math:`c_l`, only depending on :math:`x`, with `shape_range` of `()`.
    nonlinear_reaction
        The |Function| :math:`c_n`, only depending on :math:`u`, with `shape_range` of `()`.
    nonlinear_reaction_derivative
        The derivative of the |Function| :math:`c_n`, only depending on :math:`u`, with
        `shape_range` of `()`.
    dirichlet_data
        |Function| providing the Dirichlet boundary values.
    neumann_data
        |Function| providing the Neumann boundary values.
    robin_data
        Tuple of two |Functions| providing the Robin parameter and boundary values.
    outputs
        Tuple of additional output functionals to assemble. Each value must be a tuple
        of the form `(functional_type, data)` where `functional_type` is a string
        defining the type of functional to assemble and `data` is a |Function| holding
        the corresponding coefficient function. Currently implemented `functional_types`
        are:

        :l2:
            Evaluate the :math:`L^2`-product with the given data function.
        :l2_boundary:
            Evaluate the :math:`L^2`-product with the given data function on the boundary.
        :quadratic:
            Evaluate the integral of the data function scaled by the squared solution
            :math:`(u, u)`.
    parameter_ranges
        Ranges of interest for the |Parameters| of the problem.
    name
        Name of the problem.
    """

    def __init__(self, domain,
                 rhs=None, diffusion=None,
                 advection=None, nonlinear_advection=None, nonlinear_advection_derivative=None,
                 reaction=None, nonlinear_reaction=None, nonlinear_reaction_derivative=None,
                 dirichlet_data=None, neumann_data=None, robin_data=None, outputs=None,
                 parameter_ranges=None, name=None):

        assert (rhs is None
                or rhs.dim_domain == domain.dim and rhs.shape_range == ())
        assert (diffusion is None
                or diffusion.dim_domain == domain.dim and diffusion.shape_range in ((), (domain.dim, domain.dim)))
        assert (advection is None
                or advection.dim_domain == domain.dim and advection.shape_range == (domain.dim,))
        assert (nonlinear_advection is None
                or nonlinear_advection.dim_domain == 1 and nonlinear_advection.shape_range == (domain.dim,))
        assert (nonlinear_advection_derivative is None
                or (nonlinear_advection_derivative.dim_domain == 1
                    and nonlinear_advection_derivative.shape_range == (domain.dim,)))
        assert (reaction is None
                or reaction.dim_domain == domain.dim and reaction.shape_range == ())
        assert (nonlinear_reaction is None
                or nonlinear_reaction.dim_domain == 1 and nonlinear_reaction.shape_range == ())
        assert (nonlinear_reaction_derivative is None
                or nonlinear_reaction_derivative.dim_domain == 1 and nonlinear_reaction_derivative.shape_range == ())
        assert (dirichlet_data is None
                or dirichlet_data.dim_domain == domain.dim and dirichlet_data.shape_range == ())
        assert (neumann_data is None
                or neumann_data.dim_domain == domain.dim and neumann_data.shape_range == ())
        assert (robin_data is None
                or (isinstance(robin_data, tuple) and len(robin_data) == 2
                    and np.all([f.dim_domain == domain.dim and f.shape_range == () for f in robin_data])))
        assert (outputs is None
                or all(isinstance(v, tuple) and len(v) == 2
                       and v[0] in ('l2', 'l2_boundary', 'quadratic')
                       and v[1].dim_domain == domain.dim and v[1].shape_range == () for v in outputs))
        assert (parameter_ranges is None
                or (isinstance(parameter_ranges, list | tuple)
                    and len(parameter_ranges) == 2
                    and parameter_ranges[0] <= parameter_ranges[1])
                or (isinstance(parameter_ranges, dict)
                    and all(isinstance(v, list | tuple) and len(v) == 2 and v[0] <= v[1]
                            for v in parameter_ranges.values())))

        outputs = tuple(outputs) if outputs is not None else None
        parameter_ranges = (
            None if parameter_ranges is None else
            tuple(parameter_ranges) if isinstance(parameter_ranges, list | tuple) else
            FrozenDict((k, tuple(v)) for k, v in parameter_ranges.items())
        )

        self.domain = domain
        self.rhs = rhs
        self.diffusion = diffusion
        self.advection = advection
        self.nonlinear_advection = nonlinear_advection
        self.nonlinear_advection_derivative = nonlinear_advection_derivative
        self.reaction = reaction
        self.nonlinear_reaction = nonlinear_reaction
        self.nonlinear_reaction_derivative = nonlinear_reaction_derivative
        self.dirichlet_data = dirichlet_data
        self.neumann_data = neumann_data
        self.robin_data = robin_data
        self.outputs = outputs
        self.parameter_ranges = parameter_ranges
        self.name = name

    @property
    def parameter_space(self):
        if self.parameter_ranges is None:
            return None
        else:
            return ParameterSpace(self.parameters, self.parameter_ranges)
