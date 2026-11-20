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


def test_optional_candidate_noise_and_complete_loo_report():
    model = _fixed()
    candidates = np.array([[0.1], [0.4], [0.9]])
    reductions = model.candidate_variance_reduction(
        np.array([0.0]), np.array([1.0]), candidates, None
    )
    assert reductions.shape == (3,)
    selected, step_reductions = model.select_batch_candidates(
        np.array([0.0]), np.array([1.0]), candidates, None, 2
    )
    assert len(selected) == 2
    assert len(step_reductions) == 2
    report = model.calibrate_loo(0.9)
    assert set(report) == {
        "components",
        "nominal_probability",
        "empirical_coverage",
        "calibrated_coverage",
        "posterior_variance_scale",
        "calibration_scale",
        "mean_standardized_residual",
        "rms_standardized_residual",
        "mean_log_predictive_density",
    }


def test_default_append_preserves_ard_hyperparameters_exactly():
    config = gpr_optim.BQConfig()
    config.dimension = 2
    config.ard = True
    config.kernel = gpr_optim.BQKernel.SE
    config.hyper_mode = gpr_optim.BQHyperMode.MAP
    config.extra_sigma2 = 2e-5
    model = gpr_optim.BayesianQuadrature(config)
    x = np.array(
        [[0.05, 0.1], [0.2, 0.8], [0.35, 0.3],
         [0.55, 0.95], [0.75, 0.45], [0.95, 0.7]]
    )
    y = np.sin(3.0 * x[:, 0]) + 0.2 * x[:, 1]
    model.train(x, y, np.full(6, 1e-5))
    before = (
        tuple(model.lengthscales),
        float(model.magn_sigma2),
        float(model.extra_sigma2),
    )
    assert before[0][0] != before[0][1]
    appended = np.array([[0.62, 0.18]])
    model.append(
        appended,
        np.sin(3.0 * appended[:, 0]) + 0.2 * appended[:, 1],
        np.array([1e-5]),
    )
    after = (
        tuple(model.lengthscales),
        float(model.magn_sigma2),
        float(model.extra_sigma2),
    )
    assert after == before


def test_runtime_integral_and_sample_shape_match_the_c_reference():
    model = gpr_optim.BayesianQuadrature()
    x = np.array([[0.0], [0.2], [0.5], [0.75], [1.0]])
    y = x[:, 0] ** 2
    noise = np.array([1e-6, 2e-6, 4e-6, 8e-6, 16e-6])
    model.train(x, y, noise)
    mean, variance = model.integrate(np.array([0.0]), np.array([1.0]))
    tolerance = 1e-13
    assert abs(mean - 0.3357620041489735) <= tolerance
    assert abs(variance - 6.6371206824763728e-5) <= tolerance
    # A draw comes from one quadrature model, whose integral covariance cancels
    # to about five digits at the noise above; at a thousand times the noise
    # the draws agree across SIMD baselines.
    model.train(x, y, np.array([1e-3, 2e-3, 4e-3, 8e-3, 16e-3]))
    draws = model.sample_cumulative(
        np.array([0.0]), np.array([[0.2], [0.5], [0.8], [1.0]]), 3, 0x5EED
    )
    assert draws.shape == (3, 4)
    reference_draws = np.array(
        [
            [0.0015018204749450155, 0.056249355804102341,
             0.15800544728856231, 0.33069476794457892],
            [0.0060328459035203837, 0.052563530677181176,
             0.20073496803741442, 0.38084153886485039],
            [0.0083188226043919046, 0.047020890768919618,
             0.16575933019432729, 0.30772893288564629],
        ]
    )
    np.testing.assert_allclose(draws, reference_draws, rtol=0.0, atol=tolerance)
