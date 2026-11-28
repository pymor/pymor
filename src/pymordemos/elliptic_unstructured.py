# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import numpy as np
from cyclopts import App

from pymor.analyticalproblems.domaindescriptions import CircularSectorDomain
from pymor.analyticalproblems.elliptic import StationaryProblem
from pymor.analyticalproblems.functions import ConstantFunction, ExpressionFunction
from pymor.discretizers.builtin import discretize_stationary_cg

TAGS = ('stationary', 'linear', 'builtin-discretizer')

app = App(help_on_error=True, help_format='plaintext')

@app.default
def main(
    angle: float,
    num_points: int,
    clscale: float
):
    r"""Solves the 2D-Poisson equation on a circular sector of radius 1 with an unstructured mesh.

    This demo solves the Laplace equation :math:`\Delta u = 0` on a circular sector with angle
    :math:`\alpha` and radius 1
    (:class:`~pymor.analyticalproblems.domaindescriptions.CircularSectorDomain`) with the
    Dirichlet data :math:`u = \sin(\pi\varphi / \alpha)` in polar coordinates
    :math:`(r, \varphi)`. The arc of the sector is approximated by a polygon, the domain is meshed
    using Gmsh, and the problem is discretized with linear finite elements using
    :func:`~pymor.discretizers.builtin.cg.discretize_stationary_cg`. The plots show the discrete
    solution, the function :math:`r^{\pi/\alpha} \sin(\pi\varphi / \alpha)`, which solves the
    problem on the exact circular sector, and their difference.

    Note that Gmsh (https://gmsh.info/) is required for meshing.

    See :doc:`/tutorial_builtin_discretizer` for an introduction to pyMOR's builtin
    discretization toolkit. For a structured grid, see :ref:`cyclopts-pymor-demo-elliptic`.

    Parameters
    ----------
    angle
        The angle of the circular sector.
    num_points
        The number of points that form the arc of the circular sector.
    clscale
        Mesh element size scaling factor.
    """
    problem = StationaryProblem(
        domain=CircularSectorDomain(angle, radius=1, num_points=num_points),
        diffusion=ConstantFunction(1, dim_domain=2),
        rhs=ConstantFunction(np.array(0.), dim_domain=2, name='rhs'),
        dirichlet_data=ExpressionFunction('sin(angle(x) * pi/rho)', 2,
                                          {}, {'rho': angle}, name='dirichlet')
    )

    print('Discretize ...')
    m, data = discretize_stationary_cg(analytical_problem=problem, diameter=clscale)
    grid = data['grid']
    print(grid)
    print()

    print('Solve ...')
    U = m.solve()

    solution = ExpressionFunction('norm(x)**(pi/rho) * sin(angle(x) * pi/rho)', 2,
                                  {}, {'rho': angle})
    U_ref = U.space.make_array(solution(grid.centers(2)))

    m.visualize((U, U_ref, U-U_ref),
                legend=('Solution', 'Analytical solution (circular boundary)', 'Error'),
                separate_colorbars=True)


if __name__ == '__main__':
    app()
