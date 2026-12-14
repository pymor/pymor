# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""'Thermal block' diffusion problem."""

from itertools import product

from pymor.analyticalproblems.domaindescriptions import RectDomain
from pymor.analyticalproblems.elliptic import StationaryProblem
from pymor.analyticalproblems.functions import ConstantFunction, ExpressionFunction, LincombFunction
from pymor.parameters.functionals import ProjectionParameterFunctional


def thermal_block_problem(num_blocks=(3, 3), parameter_range=(0.1, 1)):
    r"""Analytical description of a 2D 'thermal block' diffusion problem.

    The problem is to solve the elliptic equation

    .. math::

        -\nabla \cdot [d(x, \mu) \nabla u(x, \mu)] = 1

    on the domain :math:`[0, 1]^2` with Dirichlet zero boundary values. The domain is
    partitioned into :math:`n_x \times n_y` blocks and the diffusion function
    :math:`d(x, \mu)` is constant on each such block :math:`i` with value :math:`\mu_i`. ::

        (0,1)------------------------(1,1)
        |          |          |          |
        |   mu_3   |   mu_4   |   mu_5   |
        |          |          |          |
        |----------+----------+----------|
        |          |          |          |
        |   mu_0   |   mu_1   |   mu_2   |
        |          |          |          |
        (0,0)------------------------(1,0)

    Parameters
    ----------
    num_blocks
        The tuple :math:`(n_x, n_y)`.
    parameter_range
        A tuple :math:`(\mu_{\min}, \mu_{\max})`. Each |Parameter| component :math:`\mu_i`
        is allowed to lie in the interval :math:`[\mu_{\min}, \mu_{\max}]`.
    """

    def parameter_functional_factory(ix, iy):
        return ProjectionParameterFunctional('diffusion',
                                             size=num_blocks[0]*num_blocks[1],
                                             index=ix + iy*num_blocks[0],
                                             name=f'diffusion_{ix}_{iy}')

    def diffusion_function_factory(ix, iy):
        if ix + 1 < num_blocks[0]:
            X = '(ix * dx <= x[0] < (ix + 1) * dx)'
        else:
            X = '(x[0] >= ix * dx)'
        if iy + 1 < num_blocks[1]:
            Y = '(iy * dy <= x[1] < (iy + 1) * dy)'
        else:
            Y = '(x[1] >= iy * dy)'
        return ExpressionFunction(f'{X} * {Y} * 1.',
                                  2, {}, {'ix': ix, 'iy': iy, 'dx': 1. / num_blocks[0], 'dy': 1. / num_blocks[1]},
                                  name=f'diffusion_{ix}_{iy}')

    return StationaryProblem(

        domain=RectDomain(),

        rhs=ConstantFunction(dim_domain=2, value=1.),

        diffusion=LincombFunction([diffusion_function_factory(ix, iy)
                                   for iy, ix in product(range(num_blocks[1]), range(num_blocks[0]))],
                                  [parameter_functional_factory(ix, iy)
                                   for iy, ix in product(range(num_blocks[1]), range(num_blocks[0]))],
                                  name='diffusion'),

        parameter_ranges=parameter_range,

        name=f'ThermalBlock({num_blocks})'

    )
