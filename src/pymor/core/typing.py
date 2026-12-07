# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sps

# don't use type Real = ... to allow using Real/Complex with isinstance
Integer = int | np.integer
Real    = int | float | np.floating
Complex = int | float | complex | np.number

# matrix types supported by NumpyMatrixOperator
if TYPE_CHECKING:
    # The public classes sparray and spmatrix are only mixins which do not provide the
    # common interface of sparse arrays and matrices (shape, dot, T, ...). This interface
    # is provided by the private base class _spbase, which is also used by scipy-stubs.
    from scipy.sparse._base import _spbase
    NumpyMatrix = np.ndarray | _spbase
else:
    # each sparse array or matrix is an instance of either sparray or spmatrix
    NumpyMatrix = np.ndarray | sps.spmatrix | sps.sparray
