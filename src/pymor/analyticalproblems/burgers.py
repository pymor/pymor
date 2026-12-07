# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Burgers-type problems."""

from pymor.analyticalproblems.domaindescriptions import CircleDomain, LineDomain, RectDomain, TorusDomain
from pymor.analyticalproblems.elliptic import StationaryProblem
from pymor.analyticalproblems.functions import ConstantFunction, ExpressionFunction
from pymor.analyticalproblems.instationary import InstationaryProblem


def burgers_problem(v=1., circle=True, initial_data_type='sin', parameter_range=(1., 2.)):
    r"""One-dimensional Burgers-type problem.

    The problem is to solve

    .. math::

        \partial_t u(x, t, \mu) + \partial_x (v \, u(x, t, \mu)^\mu) &= 0, \\
                                                  u(x, 0, \mu) &= u_0(x),

    for :math:`u` with :math:`t \in [0, 0.3]` and :math:`x \in [0, 2]`.

    Parameters
    ----------
    v
        The velocity :math:`v`.
    circle
        If `True`, impose periodic boundary conditions. Otherwise Dirichlet left,
        outflow right.
    initial_data_type
        Type of initial data (`'sin'` or `'bump'`).
    parameter_range
        The interval in which :math:`\mu` is allowed to vary.
    """
    assert initial_data_type in ('sin', 'bump')

    if initial_data_type == 'sin':
        initial_data = ExpressionFunction('0.5 * (sin(2 * pi * x[0]) + 1.)', 1)
        dirichlet_data = ConstantFunction(dim_domain=1, value=0.5)
    else:
        initial_data = ExpressionFunction('(x[0] >= 0.5) * (x[0] <= 1) * 1.', 1)
        dirichlet_data = ConstantFunction(dim_domain=1, value=0.)

    return InstationaryProblem(

        StationaryProblem(
            domain=CircleDomain([0, 2]) if circle else LineDomain([0, 2], right=None),

            dirichlet_data=dirichlet_data,

            rhs=None,

            nonlinear_advection=ExpressionFunction('abs(x)**exponent[0] * v',
                                                   1, {'exponent': 1}, {'v': v}),

            nonlinear_advection_derivative=ExpressionFunction('exponent * abs(x)**(exponent[0]-1) * sign(x) * v',
                                                              1, {'exponent': 1}, {'v': v}),
        ),

        T=0.3,

        initial_data=initial_data,

        parameter_ranges={'exponent': parameter_range},

        name=f"burgers_problem({v}, {circle}, '{initial_data_type}')"
    )


def burgers_problem_2d(vx=1., vy=1., torus=True, initial_data_type='sin', parameter_range=(1., 2.)):
    r"""Two-dimensional Burgers-type problem.

    The problem is to solve

    .. math::

        \partial_t u(x, t, \mu) + \nabla \cdot (v \, u(x, t, \mu)^\mu) &= 0, \\
                                                   u(x, 0, \mu) &= u_0(x),

    for :math:`u` with :math:`t \in [0, 0.3]`, :math:`x \in [0, 2] \times [0, 1]`.

    Parameters
    ----------
    vx
        The :math:`x` component of the velocity vector :math:`v`.
    vy
        The :math:`y` component of the velocity vector :math:`v`.
    torus
        If `True`, impose periodic boundary conditions. Otherwise,
        Dirichlet left and bottom, outflow top and right.
    initial_data_type
        Type of initial data (`'sin'` or `'bump'`).
    parameter_range
        The interval in which :math:`\mu` is allowed to vary.
    """
    assert initial_data_type in ('sin', 'bump')

    if initial_data_type == 'sin':
        initial_data = ExpressionFunction('0.5 * (sin(2 * pi * x[0]) * sin(2 * pi * x[1]) + 1.)', 2)
        dirichlet_data = ConstantFunction(dim_domain=2, value=0.5)
    else:
        initial_data = ExpressionFunction('(x[0] >= 0.5) * (x[0] <= 1) * 1', 2)
        dirichlet_data = ConstantFunction(dim_domain=2, value=0.)

    return InstationaryProblem(

        StationaryProblem(
            domain=TorusDomain([[0, 0], [2, 1]]) if torus else RectDomain([[0, 0], [2, 1]], right=None, top=None),

            dirichlet_data=dirichlet_data,

            rhs=None,

            nonlinear_advection=ExpressionFunction('abs(x[0])**exponent * v',
                                                   1, {'exponent': 1}, {'v': [vx, vy]}),

            nonlinear_advection_derivative=ExpressionFunction('exponent * abs(x[0])**(exponent-1) * sign(x[0]) * v',
                                                              1, {'exponent': 1}, {'v': [vx, vy]}),
        ),

        initial_data=initial_data,

        T=0.3,

        parameter_ranges=parameter_range,

        name=f"burgers_problem_2d({vx}, {vy}, {torus}, '{initial_data_type}')"
    )
