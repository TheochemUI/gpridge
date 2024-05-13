import pyegpr as egpr
import numpy as np
import pytest

TOL_TEST = 1e-03

def test_prior_gaussian():
    a = egpr.PriorGaussian()
    x = egpr.fieldDouble()
    x.resize(1, 2, True)
    a.mu = 5
    a.s2 = 20
    a.nu = 1
    x.assignFromEigenMatrix(np.array([888.953211438594e-006,
                                      888.953211438594e-006]))
    lpred = a.calculateLogPriorGradient(x).extractEigenMatrix()
    assert lpred.squeeze()[0] == 0.2499555523394281
    assert lpred.squeeze()[1] == 0.2499555523394281
    assert a.calculateLogPrior(x) == pytest.approx(-6.083387121416422, TOL_TEST)


def test_prior_logunif():
    lp_ref = 14.0509319087763e+000
    lpg_ref = np.array([-1.12491859766354e+003, -1.12491859766354e+003])
    a = egpr.PriorLogUnif()
    x = egpr.fieldDouble()
    x.resize(1, 2, True)
    a.mu = 50
    a.s2 = 20
    a.nu = 100
    # Broken assignment
    # x.assignFromEigenMatrix(np.array([5000, -5]))
    # Corrected
    # x.set(888.953211438594e-006)
    x.assignFromEigenMatrix(np.array([888.953211438594e-006,
                                      888.953211438594e-006]))
    lpred = a.calculateLogPriorGradient(x).extractEigenMatrix()
    assert lpred.squeeze()[0] == pytest.approx(lpg_ref[0], TOL_TEST)
    assert lpred.squeeze()[1] == pytest.approx(lpg_ref[1], TOL_TEST)
    assert a.calculateLogPrior(x) == pytest.approx(lp_ref, TOL_TEST)


def test_prior_sqrtt():
    lp_ref = 7.76849175391677e+000
    lpg_ref = -72.0591151402986e+006
    a = egpr.PriorSqrtt()
    x = egpr.fieldDouble()
    a.mu = 0
    a.s2 = 1
    a.nu = 20
    x.assignFromEigenMatrix(np.array([6.93874748072254e-009]))
    assert a.calculateLogPrior(x) == pytest.approx(lp_ref, TOL_TEST)
    assert a.calculateLogPriorGradient(x).extractEigenMatrix() == pytest.approx(lpg_ref, TOL_TEST)


def test_prior_t():
    lp_ref = -931.433340379401e-003
    lpg_ref = -7.28568485475866e-009
    a = egpr.PriorT()
    x = egpr.fieldDouble()
    a.mu = 0
    a.s2 = 1
    a.nu = 20
    x.assignFromEigenMatrix(np.array([5000, -5]))
    x.assignFromEigenMatrix(np.array([6.93874748072254e-009]))
    assert a.calculateLogPrior(x) == pytest.approx(lp_ref, TOL_TEST)
    assert a.calculateLogPriorGradient(x).extractEigenMatrix() == pytest.approx(lpg_ref, TOL_TEST)


def test_prior_unif():
    a = egpr.PriorUnif()
    x = egpr.fieldDouble()
    x.resize(1, 2, True)
    a.mu = 50
    a.s2 = 20
    a.nu = 10
    x.assignFromEigenMatrix(np.array([5000, -500]))
    lpred = a.calculateLogPriorGradient(x).extractEigenMatrix()
    assert lpred.squeeze()[0] == 0.0
    assert lpred.squeeze()[1] == 0.0
    assert a.calculateLogPrior(x) == 0.0

# TODO: PriorUnif and the rest appear to be broken?
