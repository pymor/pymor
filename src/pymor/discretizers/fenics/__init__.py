# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Discretization of |analytical problems| using FEniCS (legacy DOLFIN)."""

from pymor.discretizers.fenics.cg import discretize_stationary_cg
from pymor.discretizers.fenics.domaindiscretizer import discretize_domain
