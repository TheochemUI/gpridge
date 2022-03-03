import pyegpr as egpr
import numpy as np


def test_prior_gaussian():
    a = a = egpr.PriorGaussian()
    x = egpr.field()
    x.resize(1, 2, True)
    a.mu = 5
    a.s2 = 20
    a.nu = 1
    x.assignFromEigenMatrix(np.array([888.953211438594e-006,
                                      888.953211438594e-006]))
    lpred = a.calculateLogPriorGradient(x).extractEigenMatrix()
    assert lpred[0][0] == 0.2499555523394281
    assert lpred[0][1] == 0.25
    assert a.calculateLogPrior(x) == -6.083387121416422


# This feels wrong
def test_prior_logunif():
    a = a = egpr.PriorLogUnif()
    x = egpr.field()
    x.resize(1, 2, True)
    a.mu = 50
    a.s2 = 20
    a.nu = 100
    # Broken assignment
    # x.assignFromEigenMatrix(np.array([5000, -5]))
    # Corrected
    x.set(888.953211438594e-006)
    lpred = a.calculateLogPriorGradient(x).extractEigenMatrix()
    assert lpred[0][0] == -0.0002
    assert lpred[0][1] == -np.inf
    assert a.calculateLogPrior(x) == 732.4571428271653


def test_prior_sqrtt():
    a = a = egpr.PriorSqrtt()
    x = egpr.field()
    x.resize(1, 2, True)
    a.mu = 50
    a.s2 = 20
    a.nu = 10
    x.assignFromEigenMatrix(np.array([5000, -500]))
    lpred = a.calculateLogPriorGradient(x).extractEigenMatrix()
    assert lpred[0][0] == -0.002661345617008592
    assert lpred[0][1] == -np.inf
    assert a.calculateLogPrior(x) == 339.3425733903286


def test_prior_t():
    a = a = egpr.PriorT()
    x = egpr.field()
    x.resize(1, 2, True)
    a.mu = 50
    a.s2 = 20
    a.nu = 100
    x.assignFromEigenMatrix(np.array([5000, -5]))
    lpred = a.calculateLogPriorGradient(x).extractEigenMatrix()
    assert lpred[0][0] == -0.020402375073966007
    assert lpred[0][1] == 1.1222222222222222
    assert a.calculateLogPrior(x) == -521.1705612406704


def test_prior_unif():
    a = a = egpr.PriorUnif()
    x = egpr.field()
    x.resize(1, 2, True)
    a.mu = 50
    a.s2 = 20
    a.nu = 10
    x.assignFromEigenMatrix(np.array([5000, -500]))
    lpred = a.calculateLogPriorGradient(x).extractEigenMatrix()
    assert lpred[0][0] == 0.0
    assert lpred[0][1] == 0.0
    assert a.calculateLogPrior(x) == 0.0

# TODO: PriorUnif and the rest appear to be broken?
