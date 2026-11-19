"""Box, uniform, and Gaussian measures, and the split integral uncertainty."""

import numpy as np

import gpr_optim


def _fixed():
    config = gpr_optim.BQConfig()
    config.dimension = 1
    config.kernel = gpr_optim.BQKernel.SE
    config.hyper_mode = gpr_optim.BQHyperMode.Fixed
    config.magn_sigma2 = 1.0
    config.lengthscale = 0.4
    model = gpr_optim.BayesianQuadrature(config)
    x = np.array([[0.2], [0.5], [0.8]])
    y = np.full(3, 3.0)
    noise = np.full(3, 1e-8)
    model.train(x, y, noise)
    return model


def test_uniform_box_is_the_lebesgue_integral_over_its_volume():
    model = _fixed()
    lower = np.array([0.0])
    upper = np.array([1.0])
    empty = np.zeros(0)
    covariance = np.zeros((0, 0))
    mean, variance, mass = model.integrate_measure(
        gpr_optim.BQMeasure.LebesgueBox, lower, upper, empty, covariance)
    assert abs(mass - 1.0) < 1e-15
    assert abs(mean - 3.0) < 1e-8
    uniform_mean, uniform_variance, uniform_mass = model.integrate_measure(
        gpr_optim.BQMeasure.UniformBox, lower, upper, empty, covariance)
    assert abs(uniform_mass - 1.0) < 1e-15
    assert abs(uniform_mean - mean / mass) < 1e-12
    assert abs(uniform_variance - variance / (mass * mass)) < 1e-12


def test_uncertainty_keeps_loo_below_one_for_a_constant():
    model = _fixed()
    report = model.integrate_uncertainty(
        gpr_optim.BQMeasure.LebesgueBox,
        np.array([0.0]),
        np.array([1.0]),
        np.zeros(0),
        np.zeros((0, 0)),
    )
    assert report.loo_predictive_scale < 1.0
    assert abs(
        report.variance_model
        - (
            report.observation_noise_variance
            + report.gp_variance
            + report.hyperparameter_variance
        )
    ) < 1e-12
    assert abs(report.mean - 3.0) < 1e-8


def test_gaussian_expectation_of_a_constant_is_the_constant():
    model = _fixed()
    mean, _variance, mass = model.integrate_measure(
        gpr_optim.BQMeasure.Gaussian,
        np.zeros(0),
        np.zeros(0),
        np.array([0.5]),
        np.array([[0.04]]),
    )
    assert abs(mass - 1.0) < 1e-15
    assert abs(mean - 3.0) < 1e-8
