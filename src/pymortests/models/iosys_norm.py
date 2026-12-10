# This file is part of the pyMOR project (https://www.pymor.org).
# Copyright pyMOR developers and contributors. All rights reserved.
# License: BSD 2-Clause License (https://opensource.org/licenses/BSD-2-Clause)

from unittest import mock

import numpy as np
import pytest
import scipy.linalg as spla

from pymor.models.iosys import LTIModel, SecondOrderModel
from pymor.models.pole_residue import PoleResidueTransferFunction
from pymor.models.transfer_function import TransferFunction
from pymor.operators.constructions import IdentityOperator, ZeroOperator
from pymor.operators.numpy import NumpyMatrixOperator
from pymor.parameters.functionals import ProjectionParameterFunctional
from pymor.vectorarrays.numpy import NumpyVectorSpace
from pymortests.models.iosys_add_sub_mul import get_model

pytestmark = pytest.mark.builtin


@pytest.mark.parametrize('parametric', [False, True])
def test_hinf_norm(parametric):
    m = get_model('LTIModel', 0, parametric)

    if parametric:
        mu = m.parameters.parse([-1.])
    else:
        mu = None

    hinf_norm = m.hinf_norm(mu=mu)
    hinf_norm_f, fpeak = m.hinf_norm(mu=mu, return_fpeak=True)

    assert hinf_norm == hinf_norm_f


@pytest.mark.parametrize('preset_fpeak', [False, True])
def test_hinf_norm_presets(preset_fpeak):
    m = get_model('LTIModel', 0, False)
    hinf_norm, fpeak = m.hinf_norm(return_fpeak=True)
    presets = {'hinf_norm': hinf_norm, 'fpeak': fpeak} if preset_fpeak else {'hinf_norm': hinf_norm}
    m_presets = m.with_(presets=presets)

    assert m_presets.hinf_norm() == hinf_norm
    hinf_norm_f, fpeak_f = m_presets.hinf_norm(return_fpeak=True)
    assert hinf_norm_f == hinf_norm
    assert fpeak_f == fpeak


@pytest.mark.parametrize('alpha', [0., 1.])
def test_h2_inner_warns_on_nonzero_feedthrough(alpha):
    A = NumpyMatrixOperator(np.array([[-1.]]))
    B = NumpyMatrixOperator(np.ones((1, 1)))
    C = NumpyMatrixOperator(np.ones((1, 1)))
    D = ProjectionParameterFunctional('alpha') * NumpyMatrixOperator(np.ones((1, 1)))
    lti = LTIModel(A, B, C, D)
    tf = TransferFunction(1, 1, lambda s: np.array([[1 / (s + 1)]]))
    mu = lti.parameters.parse(alpha)
    # the warning is logged by the pole-residue form of lti
    with mock.patch.object(PoleResidueTransferFunction._logger, 'warning') as warning:
        assert np.allclose(tf.h2_inner(lti, mu=mu), 0.5)
    assert warning.called == (alpha != 0)


def get_order_zero_models(sampling_time, parametric):
    """Return an |LTIModel| and a |SecondOrderModel| without states and with nonzero D."""
    D = NumpyMatrixOperator(np.array([[3., 0.], [0., -4.], [0., 0.]]))
    if parametric:
        D = ProjectionParameterFunctional('mu') * D
    X = NumpyVectorSpace(0)
    U, Y = D.source, D.range
    lti = LTIModel(ZeroOperator(X, X), ZeroOperator(X, U), ZeroOperator(Y, X), D, sampling_time=sampling_time)
    som = SecondOrderModel(IdentityOperator(X), ZeroOperator(X, X), ZeroOperator(X, X), ZeroOperator(X, U),
                           ZeroOperator(Y, X), D=D, sampling_time=sampling_time)
    mu = lti.parameters.parse(1.) if parametric else None
    return lti, som, mu


@pytest.mark.parametrize('parametric', [False, True])
@pytest.mark.parametrize('sampling_time', [0, 1])
def test_order_zero_poles(sampling_time, parametric):
    lti, som, mu = get_order_zero_models(sampling_time, parametric)
    assert lti.poles(mu=mu).shape == (0,)
    assert som.poles(mu=mu).shape == (0,)
    lev, ew, rev = lti.get_ast_spectrum(mu=mu)
    assert len(lev) == len(ew) == len(rev) == 0


@pytest.mark.parametrize('parametric', [False, True])
@pytest.mark.parametrize('sampling_time', [0, 1])
def test_order_zero_gramians(sampling_time, parametric):
    lti, som, mu = get_order_zero_models(sampling_time, parametric)

    lti_types = ['c_lr', 'o_lr', 'c_dense', 'o_dense']
    if sampling_time == 0:
        lti_types += ['bs_c_lr', 'bs_o_lr', 'lqg_c_lr', 'lqg_o_lr', 'pr_c_lr', 'pr_o_lr', 'pr_c_dense', 'pr_o_dense',
                      ('br_c_lr', 5.), ('br_o_lr', 5.)]
    for typ in lti_types:
        gramian = lti.gramian(typ, mu=mu)
        if isinstance(typ, tuple) or typ.endswith('_lr'):
            assert gramian in lti.solution_space
            assert len(gramian) == 0
        else:
            assert gramian.shape == (0, 0)
    assert lti.hsv(mu=mu).shape == (0,)

    for typ in ('pc_lr', 'vc_lr', 'po_lr', 'vo_lr'):
        gramian = som.gramian(typ, mu=mu)
        assert gramian in som.solution_space
        assert len(gramian) == 0
    for typ in ('pc_dense', 'vc_dense', 'po_dense', 'vo_dense'):
        assert som.gramian(typ, mu=mu).shape == (0, 0)
    for sv in (som.psv, som.vsv, som.pvsv, som.vpsv):
        assert sv(mu=mu).shape == (0,)


@pytest.mark.parametrize('parametric', [False, True])
@pytest.mark.parametrize('sampling_time', [0, 1])
def test_order_zero_norms(sampling_time, parametric):
    lti, som, mu = get_order_zero_models(sampling_time, parametric)
    # the transfer function is the constant D with spectral norm 4 and Frobenius norm 5
    assert np.isclose(lti.linf_norm(mu=mu), 4)
    linf_norm, fpeak = lti.linf_norm(mu=mu, return_fpeak=True)
    assert np.isclose(linf_norm, 4)
    assert np.isclose(spla.norm(lti.transfer_function.eval_tf(fpeak, mu=mu), ord=2), 4)
    for m in (lti, som):
        assert np.isclose(m.hinf_norm(mu=mu), 4)
        assert m.hankel_norm(mu=mu) == 0
        if sampling_time > 0:
            assert np.isclose(m.h2_norm(mu=mu), 5)
    if sampling_time > 0:
        assert np.isclose(lti.l2_norm(mu=mu), 5)


def test_l2_norm_parametric():
    # for mu = 0.5, A = -0.5 and B = C = D = 1, so the impulse response is 1, 1, -0.5, 0.25, ...
    m = get_model('LTIModel', 1, True)
    assert np.isclose(m.l2_norm(mu=0.5), np.sqrt(7 / 3))
