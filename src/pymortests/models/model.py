# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

import numpy as np
import pytest

from pymor.algorithms.basic import almost_equal
from pymor.algorithms.timestepping import ExplicitEulerTimeStepper, ImplicitMidpointTimeStepper
from pymor.analyticalproblems.functions import ConstantFunction, ExpressionFunction, TimeDiscreteFunction
from pymor.analyticalproblems.thermalblock import thermal_block_problem
from pymor.core.pickle import dumps, loads
from pymor.discretizers.builtin import discretize_stationary_cg
from pymor.models.iosys import LTIModel
from pymor.models.symplectic import QuadraticHamiltonianModel
from pymor.operators.block import BlockDiagonalOperator
from pymor.operators.constructions import IdentityOperator
from pymor.vectorarrays.numpy import NumpyVectorSpace
from pymortests.base import runmodule
from pymortests.core.pickling import assert_picklable, assert_picklable_without_dumps_function

pytestmark = pytest.mark.builtin


def test_pickle(model):
    assert_picklable(model)


def test_pickle_without_dumps_function(picklable_model):
    assert_picklable_without_dumps_function(picklable_model)


def test_pickle_by_solving(model):
    m = model
    m2 = loads(dumps(m))
    m.disable_caching()
    m2.disable_caching()
    mus = m.parameters.space(1, 2).sample_randomly(3)
    for mu in mus:
        assert np.all(almost_equal(m.solve(mu), m2.solve(mu)))


def test_StationaryModel_deaffinize():

    p = thermal_block_problem((2, 2)).with_(
        dirichlet_data=ExpressionFunction('x[0]', 2),
        outputs=[('l2', ConstantFunction(1., 2))]
    )
    m, _ = discretize_stationary_cg(p, diameter=1/10)

    U_aff = m.solve([1, 1, 1, 1])
    m_deaff = m.deaffinize(U_aff)

    mu = m.parameters.parse([0.1, 10, 7, 1])

    U = m.solve(mu)
    U_deaff = m_deaff.solve(mu)
    assert np.all(almost_equal(U, U_deaff + U_aff))
    assert np.allclose(m.output(mu), m_deaff.output(mu))


@pytest.mark.parametrize('block_phase_space', [False, True])
def test_quadratic_hamiltonian_model(block_phase_space):
    """Check QuadraticHamiltonianModel with implicit midpoint rule."""
    if block_phase_space:
        H_op = BlockDiagonalOperator([IdentityOperator(NumpyVectorSpace(1))] * 2)
    else:
        phase_space = NumpyVectorSpace(2)
        H_op = IdentityOperator(phase_space)

    model = QuadraticHamiltonianModel(
        3,
        H_op.source.ones(),
        H_op,
        h=H_op.range.from_numpy(np.array([1, 0])),
        time_stepper=ImplicitMidpointTimeStepper(3),
        name='test_mass_spring_model'
    )

    res = model.solve()

    ham = model.eval_hamiltonian(res)

    # check preservation of the Hamiltonian
    assert np.allclose(ham, ham[0])


@pytest.mark.parametrize('nt', [4, 5])
@pytest.mark.parametrize('T', [4, 5])
@pytest.mark.parametrize('p', [1, 2])
@pytest.mark.parametrize('m', [1, 2])
@pytest.mark.parametrize('sampling_time', [0, 1])
def test_lti_solve(sampling_time, m, p, T, nt):
    if sampling_time == 0:
        time_stepper = ExplicitEulerTimeStepper(nt)
    else:
        time_stepper = None
    lti = LTIModel.from_matrices(np.diag([-0.1, -0.2]), np.ones((2, m)), np.ones((p, 2)),
                                 sampling_time=sampling_time,
                                 T=T, initial_data=np.array([1, 2]), time_stepper=time_stepper)
    if m == 1:
        f = '[sin(t[0])]'
    else:
        f = '[sin(t[0]),sin(2*t[0])]'

    X = lti.solve(input=f)
    assert X.dim == 2
    if sampling_time == 0:
        assert len(X) == nt + 1
    else:
        assert len(X) == T + 1

    y = lti.output(input=f)
    assert y.shape[0] == p
    assert y.shape[1] == len(X)

    y_impulse = lti.impulse_resp()
    assert y_impulse.shape[:2] == y.shape
    assert y_impulse.shape[2] == m

    y_impulse2, X_impulse = lti.impulse_resp(return_solution=True)
    assert np.all(y_impulse == y_impulse2)
    assert isinstance(X_impulse, tuple)
    assert all(Xi.dim == 2 for Xi in X_impulse)
    assert all(len(Xi) == len(X) for Xi in X_impulse)

    y_step = lti.step_resp()
    assert y_step.shape[:2] == y.shape
    assert y_step.shape[2] == m

    y_step2, X_step = lti.step_resp(return_solution=True)
    assert np.all(y_step == y_step2)
    assert isinstance(X_step, tuple)
    assert all(Xi.dim == 2 for Xi in X_step)
    assert all(len(Xi) == len(X) for Xi in X_step)



@pytest.mark.parametrize('sampling_time', [0, 1])
def test_lti_output_time_discrete_input(sampling_time):
    # sampling an input at the time points of the time stepper must not change the output
    T, nt = 4, 4
    time_stepper = ExplicitEulerTimeStepper(nt) if sampling_time == 0 else None
    lti = LTIModel.from_matrices(np.diag([-0.1, -0.2]), np.ones((2, 2)), np.ones((1, 2)), D=np.ones((1, 2)),
                                 sampling_time=sampling_time, T=T, initial_data=np.array([1, 2]),
                                 time_stepper=time_stepper)
    t = np.linspace(0, T, nt + 1)
    u = np.stack([np.sin(t), np.cos(2 * t)], axis=1)

    y_expression = lti.output(input='[sin(t[0]), cos(2*t[0])]')
    for interpolation in ['linear', 'constant']:
        y = lti.output(input=TimeDiscreteFunction(t, u, interpolation=interpolation))
        assert np.allclose(y, y_expression)
        
        
@pytest.mark.parametrize('T', [2, 5])
def test_discrete_lti_output_time_varying_input(T):
    # x_{k+1} = 0.5 * x_k + u_k, y_k = x_k + u_k with x_0 = 0 and u_k = k
    lti = LTIModel.from_matrices(np.array([[0.5]]), np.eye(1), np.eye(1), D=np.eye(1), sampling_time=1, T=T)
    y = lti.output(input='[t[0]]')

    x, y_expected = 0., []
    for k in range(T + 1):
        y_expected.append(x + k)
        x = 0.5 * x + k
    assert np.allclose(y.ravel(), y_expected)


if __name__ == '__main__':
    runmodule(filename=__file__)
