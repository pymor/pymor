# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

"""Collection of concrete example |Models|."""

def thermal_block_example(diameter=1/100):
    """Return 2x2 thermal block example.

    Parameters
    ----------
    diameter
        Grid element diameter.

    Returns
    -------
    fom
        Thermal block problem as a |StationaryModel|.
    """
    from pymor.analyticalproblems.thermalblock import thermal_block_problem
    from pymor.discretizers.builtin import discretize_stationary_cg

    p = thermal_block_problem((2, 2))
    fom, _ = discretize_stationary_cg(p, diameter=diameter)
    return fom

def penzl_example():
    """Return Penzl's example.

    Returns
    -------
    fom
        Penzl's FOM example as an |LTIModel|.
    """
    import numpy as np
    import scipy.sparse as sps

    from pymor.models.iosys import LTIModel

    n = 1006
    A1 = np.array([[-1, 100], [-100, -1]])
    A2 = np.array([[-1, 200], [-200, -1]])
    A3 = np.array([[-1, 400], [-400, -1]])
    A4 = sps.diags(np.arange(-1., -n + 5, -1.))
    A = sps.block_diag((A1, A2, A3, A4))
    B = np.ones((n, 1))
    B[:6] = 10
    C = B.T
    fom = LTIModel.from_matrices(A, B, C)

    return fom

def penzl_mimo_example(n, m=2, p=3):
    """Return modified multiple-input multiple-output Penzl's example.

    Parameters
    ----------
    n
        Model order.

    Returns
    -------
    fom
        Penzl's FOM example as an |LTIModel|.
    """
    import numpy as np
    import scipy.sparse as sps

    from pymor.models.iosys import LTIModel

    A1 = np.array([[-1, 100], [-100, -1]])
    A2 = np.array([[-1, 200], [-200, -1]])
    A3 = np.array([[-1, 400], [-400, -1]])
    A4 = sps.diags(np.arange(-1., -n + 5, -1.))
    A = sps.block_diag((A1, A2, A3, A4))
    B = np.arange(m*n).reshape(n, m)
    C = np.arange(p*n).reshape(p, n)
    return LTIModel.from_matrices(A, B, C)

def msd_example(n=6, m=2, m_i=4, k_i=4, c_i=1, as_lti=False):
    """Mass-spring-damper model as (port-Hamiltonian) linear time-invariant system.

    Taken from :cite:`GPBV12`.

    Parameters
    ----------
    n
        The order of the model.
    m
        The number of inputs and outputs of the model.
    m_i
        The weight of the masses.
    k_i
        The stiffness of the springs.
    c_i
        The amount of damping.
    as_lti
        If `True`, the matrices of the standard linear time-invariant system are returned.
        Otherwise, the matrices of the port-Hamiltonian linear time-invariant system are returned.

    Returns
    -------
    fom
        Mass-spring-damper model as an |LTIModel| (if `as_lti` is `True`)
        or |PHLTIModel| (if `as_lti` is `False`).
    """
    import numpy as np
    import scipy.linalg as spla

    from pymor.models.iosys import LTIModel, PHLTIModel

    assert n % 2 == 0
    n //= 2

    A = np.array(
        [[0, 1 / m_i, 0, 0, 0, 0], [-k_i, -c_i / m_i, k_i, 0, 0, 0],
         [0, 0, 0, 1 / m_i, 0, 0], [k_i, 0, -2 * k_i, -c_i / m_i, k_i, 0],
         [0, 0, 0, 0, 0, 1 / m_i], [0, 0, k_i, 0, -2 * k_i, -c_i / m_i]])

    if m == 2:
        B = np.array([[0, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0]]).T
        C = np.array([[0, 1 / m_i, 0, 0, 0, 0], [0, 0, 0, 1 / m_i, 0, 0]])
    elif m == 1:
        B = np.array([[0, 1, 0, 0, 0, 0]]).T
        C = np.array([[0, 1 / m_i, 0, 0, 0, 0]])
    else:
        assert False

    J_i = np.array([[0, 1], [-1, 0]])
    J = np.kron(np.eye(3), J_i)
    R_i = np.array([[0, 0], [0, c_i]])
    R = np.kron(np.eye(3), R_i)

    for i in range(4, n + 1):
        B = np.vstack((B, np.zeros((2, m))))
        C = np.hstack((C, np.zeros((m, 2))))

        J = np.block([
            [J, np.zeros(((i - 1) * 2, 2))],
            [np.zeros((2, (i - 1) * 2)), J_i]
        ])

        R = np.block([
            [R, np.zeros(((i - 1) * 2, 2))],
            [np.zeros((2, (i - 1) * 2)), R_i]
        ])

        A = np.block([
            [A, np.zeros(((i - 1) * 2, 2))],
            [np.zeros((2, i * 2))]
        ])

        A[2 * i - 2, 2 * i - 2] = 0
        A[2 * i - 1, 2 * i - 1] = -c_i / m_i
        A[2 * i - 3, 2 * i - 2] = k_i
        A[2 * i - 2, 2 * i - 1] = 1 / m_i
        A[2 * i - 2, 2 * i - 3] = 0
        A[2 * i - 1, 2 * i - 2] = -2 * k_i
        A[2 * i - 1, 2 * i - 4] = k_i

    Q = spla.solve(J - R, A)
    G = B
    D = np.zeros((m, m))
    S = (D + D.T) / 2
    N = -(D - D.T) / 2

    if as_lti:
        return LTIModel.from_matrices(A, B, C, D)

    return PHLTIModel.from_matrices(J, R, G, S=S, N=N, Q=Q)

def transfer_function_delay_example(tau=1, a=-0.1):
    """Return transfer function of a 1D system with input delay.

    Parameters
    ----------
    tau
        Time delay.
    a
        The matrix A in the 1D system as a scalar.

    Returns
    -------
    tf
        Delay model as a |TransferFunction|.
    """
    import numpy as np

    from pymor.models.transfer_function import TransferFunction

    def H(s):
        return np.array([[np.exp(-tau * s) / (s - a)]])

    def dH(s):
        return np.array([[(-tau*s + tau*a - 1) * np.exp(-tau * s) / (s - a) ** 2]])

    tf = TransferFunction(1, 1, H, dH)

    return tf

def heat_equation_example(grid_intervals=50, nt=50):
    """Return heat equation example with a high-conductivity and two parametrized channels.

    Parameters
    ----------
    grid_intervals
        Number of intervals in each direction of the two-dimensional |RectDomain|.
    nt
        Number of time steps.

    Returns
    -------
    fom
        Heat equation problem as an |InstationaryModel|.
    """
    from pymor.analyticalproblems.domaindescriptions import RectDomain
    from pymor.analyticalproblems.elliptic import StationaryProblem
    from pymor.analyticalproblems.functions import ConstantFunction, ExpressionFunction, LincombFunction
    from pymor.analyticalproblems.instationary import InstationaryProblem
    from pymor.discretizers.builtin import discretize_instationary_cg
    from pymor.parameters.functionals import ExpressionParameterFunctional

    # setup analytical problem
    problem = InstationaryProblem(

        StationaryProblem(
            domain=RectDomain(top='dirichlet', bottom='neumann'),

            diffusion=LincombFunction(
                [ConstantFunction(1., dim_domain=2),
                 ExpressionFunction('(0.45 < x[0] < 0.55) * (x[1] < 0.7) * 1.',
                                    dim_domain=2),
                 ExpressionFunction('(0.35 < x[0] < 0.40) * (x[1] > 0.3) * 1. + '
                                    '(0.60 < x[0] < 0.65) * (x[1] > 0.3) * 1.',
                                    dim_domain=2)],
                [1.,
                 100. - 1.,
                 ExpressionParameterFunctional('top[0] - 1.', {'top': 1})]
            ),

            rhs=ConstantFunction(value=100., dim_domain=2) * ExpressionParameterFunctional('sin(10*pi*t[0])', {'t': 1}),

            dirichlet_data=ConstantFunction(value=0., dim_domain=2),

            neumann_data=ExpressionFunction('(0.45 < x[0] < 0.55) * -1000.', dim_domain=2),
        ),

        T=1.,

        initial_data=ExpressionFunction('(0.45 < x[0] < 0.55) * (x[1] < 0.7) * 10.', dim_domain=2)
    )

    # discretize using continuous finite elements
    fom, _ = discretize_instationary_cg(analytical_problem=problem, diameter=1./grid_intervals, nt=nt)

    return fom

def heat_equation_non_parametric_example(diameter=0.1, nt=100):
    """Return non-parametric heat equation example with one output.

    Parameters
    ----------
    diameter
        Diameter option for the domain discretizer.
    nt
        Number of time steps.

    Returns
    -------
    fom
        Heat equation problem as an |InstationaryModel|.
    """
    from pymor.analyticalproblems.domaindescriptions import RectDomain
    from pymor.analyticalproblems.elliptic import StationaryProblem
    from pymor.analyticalproblems.functions import ConstantFunction, ExpressionFunction
    from pymor.analyticalproblems.instationary import InstationaryProblem
    from pymor.discretizers.builtin import discretize_instationary_cg

    p = InstationaryProblem(
        StationaryProblem(
            domain=RectDomain([[0., 0.], [1., 1.]], left='robin', right='robin', top='robin', bottom='robin'),
            diffusion=ConstantFunction(1., 2),
            robin_data=(ConstantFunction(1., 2), ExpressionFunction('(x[0] < 1e-10) * 1.', 2)),
            outputs=[('l2_boundary', ExpressionFunction('(x[0] > (1 - 1e-10)) * 1.', 2))]
        ),
        ConstantFunction(0., 2),
        T=1.
    )

    fom, _ = discretize_instationary_cg(p, diameter=diameter, nt=nt)

    return fom

def heat_equation_1d_example(diameter=0.01, nt=100):
    """Return parametric 1D heat equation example with one output.

    Parameters
    ----------
    diameter
        Diameter option for the domain discretizer.
    nt
        Number of time steps.

    Returns
    -------
    fom
        Heat equation problem as an |InstationaryModel|.
    """
    from pymor.analyticalproblems.domaindescriptions import LineDomain
    from pymor.analyticalproblems.elliptic import StationaryProblem
    from pymor.analyticalproblems.functions import ConstantFunction, ExpressionFunction, LincombFunction
    from pymor.analyticalproblems.instationary import InstationaryProblem
    from pymor.discretizers.builtin import discretize_instationary_cg
    from pymor.parameters.functionals import ProjectionParameterFunctional

    p = InstationaryProblem(
        StationaryProblem(
            domain=LineDomain([0., 1.], left='robin', right='robin'),
            diffusion=LincombFunction([ExpressionFunction('(x[0] <= 0.5) * 1.', 1),
                                       ExpressionFunction('(0.5 < x[0]) * 1.', 1)],
                                      [1,
                                       ProjectionParameterFunctional('diffusion')]),
            robin_data=(ConstantFunction(1., 1), ExpressionFunction('(x[0] < 1e-10) * 1.', 1)),
            outputs=(('l2_boundary', ExpressionFunction('(x[0] > (1 - 1e-10)) * 1.', 1)),),
        ),
        ConstantFunction(0., 1),
        T=3.
    )

    fom, _ = discretize_instationary_cg(p, diameter=diameter, nt=nt)

    return fom

def stokes_2Dexample(mesh_resolution=4, rhs=None):
    r"""Return a discretization of a parametric, stationary Stokes equation on the unit disk.

    Discretizes the following Stokes equation

    .. math::

        - \mu \Delta u(x, \mu) + \nabla p(x, \mu) & = f(x) \text{ in } \Omega \\
        \nabla \cdot u(x, \mu) & = 0 \text{ in } \Omega

    with homogeneous Dirichlet boundary conditions, where :math:`\mu` is the dynamic viscosity
    and :math:`\Omega` is the unit disk. To eliminate the singularity of the saddle-point system,
    one pressure node is set to zero.

    Parameters
    ----------
    mesh_resolution
        The number of mesh refinements performed by the scikit-fem discretizer on the unit disk.
    rhs
        The |Function| f. `rhs.dim_domain` has to be 2, whereas `rhs.shape_range` has to be `(2,)`.
        If `None`, a default right-hand side is chosen.

    Returns
    -------
    fom
        Discretized Stokes equation as a |SaddlePointModel|.
    """
    import numpy as np

    from pymor.core.config import config
    config.require('SCIKIT_FEM')

    from skfem.assembly import Basis, asm
    from skfem.element import ElementTriP1, ElementTriP2, ElementVector
    from skfem.mesh import MeshTri
    from skfem.models.general import divergence
    from skfem.models.poisson import mass, vector_laplace
    from skfem.utils import bmat, condense

    from pymor.analyticalproblems.functions import ExpressionFunction, Function
    from pymor.bindings.scipy import ScipySpSolveSolver
    from pymor.discretizers.skfem.cg import VectorL2Functional
    from pymor.models.saddle_point import SaddlePointModel
    from pymor.operators.constructions import LincombOperator
    from pymor.operators.numpy import NumpyMatrixOperator
    from pymor.parameters.base import Parameters
    from pymor.parameters.functionals import ExpressionParameterFunctional
    from pymor.vectorarrays.numpy import NumpyVectorSpace

    if rhs is None:
        rhs = ExpressionFunction(('[0, x[0]]'), dim_domain=2)

    assert isinstance(rhs, Function)
    assert rhs.dim_domain == 2
    assert rhs.shape_range == (2,)

    mesh = MeshTri.init_circle(mesh_resolution)

    # Taylor-Hood discretization
    element = {'u': ElementVector(ElementTriP2()), 'p': ElementTriP1()}
    basis = {variable: Basis(mesh, e, intorder=3) for variable, e in element.items()}

    # assemble
    A = asm(vector_laplace, basis['u'])
    B = (-1) * asm(divergence, basis['u'], basis['p'])
    C = asm(mass, basis['p'])
    u_product = A
    p_product = C

    K = bmat([[A, B.T], [B, 0 * C]], 'csr')
    f = VectorL2Functional(basis['u'], rhs).assemble().as_range_array().to_numpy().reshape(-1)
    rhs = np.concatenate([f, basis['p'].zeros()])

    # dirichlet boundary values, fix one pressure node to zero
    D_u = basis['u'].get_dofs().flatten()
    D_p = np.array(basis['p'].get_dofs().flatten()[[0]])
    D_all = np.concatenate([D_u, D_p + A.shape[0]])

    # condense
    K_c, rhs_c, _, I = condense(K, rhs, D=D_all, expand=True)
    free_u = len(I[I < A.shape[0]])

    # extract blocks
    A_c = K_c[:free_u, :free_u]
    B_c = K_c[free_u:, :free_u]

    all_u = np.arange(u_product.shape[0])
    all_p = np.arange(p_product.shape[0])
    free_idx_u = np.setdiff1d(all_u, D_u)
    free_idx_p = np.setdiff1d(all_p, D_p)
    u_product_c = u_product[np.ix_(free_idx_u, free_idx_u)]
    p_product_c = p_product[np.ix_(free_idx_p, free_idx_p)]

    # build operators and fom
    mu = ExpressionParameterFunctional('mu', Parameters({'mu': 1}), name='mu')
    A = LincombOperator(operators=[NumpyMatrixOperator(A_c)], coefficients=[mu])
    B = NumpyMatrixOperator(B_c)

    U_space = NumpyVectorSpace(free_u)
    f = U_space.make_array(rhs_c[:free_u])

    u_product = NumpyMatrixOperator(u_product_c)
    p_product = NumpyMatrixOperator(p_product_c)

    fom = SaddlePointModel(A=A, B=B, f=f, u_product=u_product, p_product=p_product, solver=ScipySpSolveSolver())

    return fom


def two_dimensional_parametric_diffusion(diameter=1/50):
    r"""Return a simple elliptic parameter-dependent model.

    Discretizes the following two-dimensional diffusion problem with
    parametrized diffusion, right hand side and Dirichlet boundary condition:

    .. math::

        -\nabla\cdot\big(\sigma(x, \mu)\nabla u(x, \mu)\big) = f(x, \mu),\quad x=(x_1,x_2)\in\Omega,

    on the domain :math:`\Omega:= (0, 1)^2 \subset \mathbb{R}^2` with data
    functions :math:`f((x_1, x_2), \mu) = 10 \cdot \mu + 0.1`,
    :math:`\sigma((x_1, x_2), \mu) = (1 - x_1) \cdot \mu + x_1`, and
    Dirichlet boundary conditions

    .. math::

        u((x_1, x_2), \mu) = 2x_1\mu + 0.5,\quad x=(x_1, x_2) \in \partial\Omega.

    The outputs of the model are given as the :math:`L^2`-product of the solution with
    the right hand side respectively Dirichlet boundary data.

    Parameters
    ----------
    diameter
        Grid element diameter.

    Returns
    -------
    fom
        Diffusion problem as a |StationaryModel|.
    """
    from pymor.analyticalproblems.functions import ConstantFunction, ExpressionFunction, LincombFunction
    from pymor.parameters.functionals import ProjectionParameterFunctional
    rhs = LincombFunction(
            [ExpressionFunction('10', 2), ConstantFunction(1., 2)],
            [ProjectionParameterFunctional('mu'), 0.1])
    dirichlet_data = LincombFunction(
            [ExpressionFunction('2 * x[0]', 2), ConstantFunction(1., 2)],
            [ProjectionParameterFunctional('mu'), 0.5])
    diffusion = LincombFunction(
            [ExpressionFunction('1 - x[0]', 2), ExpressionFunction('x[0]', 2)],
            [ProjectionParameterFunctional('mu'), 1])

    from pymor.analyticalproblems.domaindescriptions import RectDomain
    from pymor.analyticalproblems.elliptic import StationaryProblem
    problem = StationaryProblem(
        domain=RectDomain(),
        rhs=rhs,
        diffusion=diffusion,
        dirichlet_data=dirichlet_data,
        outputs=[('l2', rhs), ('l2_boundary', dirichlet_data)],
        name='2DProblem'
    )

    from pymor.discretizers.builtin.cg import discretize_stationary_cg
    fom, _ = discretize_stationary_cg(problem, diameter=diameter)

    return fom


# Base URL of the SLICOT benchmark examples, see
# https://www.slicot.org/20-site/126-benchmark-examples-for-model-reduction
_SLICOT_BENCHMARK_BASE_URL = 'https://www.slicot.org/objects/software/shared/bench-data'

# 'Orr-Som' is not included as the data file does not contain a B matrix
_SLICOT_BENCHMARKS = {
    'CDPLAYER': ('CDplayer', 'dab015dd871a32644a9ac08dea4579c7'),
    'MNA_1': ('MNA_1', '3f3129ef26da51d244e95eda74adc5e9'),
    'MNA_2': ('MNA_2', 'b51c2285d814a9474911aa2ac99ede82'),
    'MNA_3': ('MNA_3', '8bc3dd9734467be1d916ce382be5a09d'),
    'MNA_4': ('MNA_4', '505119ab586871f228a54ba8d1cb81b9'),
    'MNA_5': ('MNA_5', '0120332b8fcd14479db1f80e5378a43a'),
    'BEAM': ('beam', '749d51799347c5c29fba6af0f4797452'),
    'BUILD': ('build', '3aab5dd422202df27a7c08c8235cb8e1'),
    'EADY': ('eady', 'cab5d11731039836d5bcaa451d604174'),
    'FOM': ('fom', '65c6593ddad7ad55cde290aed641e213'),
    'HEAT-CONT': ('heat-cont', '4f4de67c2040bbec27a3dbf90c58deb8'),
    'HEAT-DISC': ('heat-disc', 'c129a54c96ed6f64c7a796a5954e4e7c'),
    'ISS': ('iss', 'e4f81bf4c4dc4f9d65dc9d3195a464a1'),
    'PDE': ('pde', '0ef3d4673f057dc118e09b56f82919df'),
    'PEEC': ('peec', '4613034037df6628a5115c38b6c43cf3'),
    'RANDOM': ('random', '84d2a6b7b0fbddd3ae30de72eca2b8e5'),
    'TLINE': ('tline', '25a27a1ba7c133b5cf820b2c54610187'),
}

def slicot_model_names():
    """Return a list of available SLICOT benchmark models.

    See :meth:`~pymor.models.examples.slicot_model` for details.
    """
    return [m[0] for m in _SLICOT_BENCHMARKS.values()]


def slicot_model(name):
    r"""Return a SLICOT benchmark example as an |LTIModel|.

    Downloads the MAT-file of the SLICOT benchmark example `name` (see
    https://www.slicot.org/20-site/126-benchmark-examples-for-model-reduction),
    caches it in pooch's OS dependent default data directory (e.g.
    `~/.cache/pooch` on Linux) and returns the corresponding |LTIModel|.

    Parameters
    ----------
    name
        Name of the benchmark model. Use
        :meth:`~pymor.models.examples.slicot_model_names` to get a list
        of available models.

    Returns
    -------
    model
        The SLICOT benchmark model as a |LTIModel|.
    """
    from pymor.core.config import config
    config.require('POOCH')

    import numpy as np
    import pooch
    from packaging.version import parse
    from scipy.io import loadmat
    from scipy.sparse import dia_array, issparse

    from pymor.models.iosys import LTIModel

    if name.upper() not in _SLICOT_BENCHMARKS:
        raise ValueError(
            f"Unknown SLICOT benchmark model '{name}'. Available models: {slicot_model_names()}"
        )
    name = name.upper()

    filename, md5 = _SLICOT_BENCHMARKS[name]

    def convert_matrix(M):
        if M is None:
            return None
        if issparse(M):
            return M.tocsc().astype(np.float64)
        return M.astype(np.float64)

    unpacked = pooch.retrieve(
        f'{_SLICOT_BENCHMARK_BASE_URL}/{filename}.zip',
        known_hash=f'md5:{md5}',
        processor=pooch.Unzip(),
    )
    mat_path = next(p for p in unpacked if p.endswith('.mat'))

    if parse(config.SCIPY_VERSION) >= parse('1.15'):
        data = loadmat(mat_path, spmatrix=False)
    else:
        data = loadmat(mat_path)

    A = convert_matrix(data['A'])
    B = convert_matrix(data['B'])
    C = convert_matrix(data['C']) if 'C' in data else B.T
    D = convert_matrix(data['D']) if 'D' in data else None
    E = convert_matrix(data['E']) if 'E' in data else None

    m = LTIModel.from_matrices(A, B, C, D=D, E=E, name='SLICOT_' + name)

    match name:
        case 'BEAM':
            m = m.with_(A=m.A.with_(matrix=m.A.matrix.toarray()))
        case 'BUILD':
            m = m.with_(A=m.A.with_(matrix=m.A.matrix.toarray()))
        case 'HEAT-DISC':
            m = m.with_(sampling_time=1)
        case 'TLINE':
            m = m.with_(A=m.A.with_(matrix=dia_array(m.A.matrix)))

    return m
