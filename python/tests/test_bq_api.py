"""Every gpr_bq_* C function is reached through the Python wrapper here.

The scenario is one noiseless observation (x0 = 0.3, y = 1.5) of a
squared-exponential process with signal variance 2 and length scale 0.5 and
no mean basis, so each moment is an erf expression. The same constants are
pinned in the C, C++, Rust, R, Julia and Fortran tests.
"""

import numpy as np
import pytest

import gpr_optim
from gpr_optim.errors import InvalidArgumentError, NotTrainedError

CLOSED_FORM = 1e-10


def _config(**changes):
    config = gpr_optim.BQConfig()
    config.dimension = 1
    config.kernel = gpr_optim.BQKernel.SE
    config.hyper_mode = gpr_optim.BQHyperMode.Fixed
    config.magn_sigma2 = 2.0
    config.lengthscale = 0.5
    config.use_prior_mean = False
    for name, value in changes.items():
        setattr(config, name, value)
    return config


def _scenario():
    model = gpr_optim.BayesianQuadrature(_config())
    model.train(np.array([[0.3]]), np.array([1.5]), np.array([0.0]))
    return model


def _predict(model, query):
    mean, variance = model.predict(np.array([[query]]))
    return float(mean[0]), float(variance[0])


def test_construction_and_handle_queries():
    config = _config(dimension=3, ard=True)
    model = gpr_optim.BayesianQuadrature(config)
    assert model.dimension == 3
    assert model.n_lengthscales == 3
    assert model.n_observations == 0
    config.ard = False
    assert gpr_optim.BayesianQuadrature(config).n_lengthscales == 1
    assert gpr_optim.BayesianQuadrature().dimension == 1


def test_invalid_configuration_raises_invalid_argument_error():
    with pytest.raises(InvalidArgumentError):
        gpr_optim.BayesianQuadrature(_config(dimension=0))


def test_prediction_matches_the_single_observation_closed_form():
    model = _scenario()
    mean, variance = _predict(model, 0.3)
    assert mean == pytest.approx(1.5, abs=CLOSED_FORM)
    assert variance == pytest.approx(0.0, abs=CLOSED_FORM)
    mean, variance = _predict(model, 0.8)
    assert mean == pytest.approx(0.9097959895689501, abs=CLOSED_FORM)
    assert variance == pytest.approx(1.2642411176571153, abs=CLOSED_FORM)


def test_kernel_mean_and_double_integral_match_erf_closed_forms():
    model = _scenario()
    lower = np.array([0.0])
    upper = np.array([1.0])
    z = model.kernel_mean(lower, upper, np.array([[0.3]]))
    assert z.shape == (1,)
    assert z[0] == pytest.approx(1.6167507298728494, abs=CLOSED_FORM)
    omega = model.kernel_double_integral(lower, upper)
    assert omega == pytest.approx(1.527911309881829, abs=CLOSED_FORM)


def test_hyperparameter_setters_and_getters_keep_closed_form_values():
    model = _scenario()
    assert model.magn_sigma2 == 2.0
    assert model.extra_sigma2 == 0.0
    assert model.lengthscales == [0.5]

    model.lengthscales = [0.25]
    assert model.lengthscales == [0.25]
    assert model.magn_sigma2 == 2.0
    mean, _ = _predict(model, 0.8)
    assert mean == pytest.approx(0.20300292485491905, abs=CLOSED_FORM)

    model.magn_sigma2 = 3.0
    assert model.magn_sigma2 == 3.0
    assert model.lengthscales == [0.25]
    _, variance = _predict(model, 0.8)
    assert variance == pytest.approx(2.9450530833337973, abs=CLOSED_FORM)

    model.extra_sigma2 = 0.5
    assert model.extra_sigma2 == 0.5
    mean, variance = _predict(model, 0.3)
    assert mean == pytest.approx(1.2857142857142858, abs=CLOSED_FORM)
    assert variance == pytest.approx(0.4285714285714284, abs=CLOSED_FORM)

    with pytest.raises(InvalidArgumentError):
        model.lengthscales = [-1.0]
    with pytest.raises(InvalidArgumentError):
        model.magn_sigma2 = 0.0
    with pytest.raises(InvalidArgumentError):
        model.extra_sigma2 = -0.5
    assert model.magn_sigma2 == 3.0


def test_signal_variance_keeps_trained_ard_lengthscales():
    config = _config(dimension=2, ard=True, hyper_mode=gpr_optim.BQHyperMode.ML)
    config.magn_sigma2 = 0.0
    model = gpr_optim.BayesianQuadrature(config)
    points = np.array(
        [
            [0.10, 0.15],
            [0.85, 0.20],
            [0.30, 0.80],
            [0.70, 0.75],
            [0.50, 0.45],
            [0.05, 0.60],
        ]
    )
    values = np.sin(6.0 * points[:, 0]) + 0.2 * points[:, 1]
    model.train(points, values, np.full(6, 1e-6))
    trained = list(model.lengthscales)
    assert abs(trained[0] - trained[1]) > 1e-3
    model.magn_sigma2 = 2.5
    assert model.lengthscales == trained
    signal = model.magn_sigma2
    model.lengthscales = trained
    assert model.magn_sigma2 == signal


def test_reset_drops_observations_and_applies_the_new_configuration():
    model = _scenario()
    assert model.n_observations == 1
    model.reset(_config(dimension=2, ard=True))
    assert model.n_observations == 0
    assert model.dimension == 2
    assert model.n_lengthscales == 2
    with pytest.raises(NotTrainedError):
        model.integrate(np.zeros(2), np.ones(2))
    with pytest.raises(InvalidArgumentError):
        model.reset(_config(dimension=0))
    assert model.dimension == 2


def test_basis_selection_round_trips_and_returns_the_enum():
    model = _scenario()
    assert model.basis == gpr_optim.BQBasis.FollowConfig
    for wanted in (
        gpr_optim.BQBasis.Constant,
        gpr_optim.BQBasis.None_,
        gpr_optim.BQBasis.FollowConfig,
    ):
        model.set_basis(wanted)
        assert isinstance(model.basis, gpr_optim.BQBasis)
        assert model.basis == wanted
    with pytest.raises(InvalidArgumentError):
        model.set_basis(gpr_optim.BQBasis.Affine)
    assert model.basis == gpr_optim.BQBasis.FollowConfig


def test_measures_integrate_a_constant_exactly_with_the_constant_basis():
    model = gpr_optim.BayesianQuadrature(_config(use_prior_mean=True))
    model.train(np.array([[0.2], [0.5], [0.8]]), np.full(3, 3.7), np.zeros(3))
    lower, upper = np.array([0.0]), np.array([2.0])
    gaussian_mean, covariance = np.array([0.4]), np.array([[0.09]])
    empty = np.zeros(0)
    none = np.zeros((0, 0))
    mean, _, mass = model.integrate_measure(
        gpr_optim.BQMeasure.Gaussian, lower, upper, gaussian_mean, covariance
    )
    assert mean == pytest.approx(3.7, abs=1e-12)
    assert mass == 1.0
    mean, _, mass = model.integrate_measure(
        gpr_optim.BQMeasure.LebesgueBox, lower, upper, empty, none
    )
    assert mean == pytest.approx(7.4, abs=1e-12)
    assert mass == 2.0
    mean, _, _ = model.integrate_measure(
        gpr_optim.BQMeasure.UniformBox, lower, upper, empty, none
    )
    assert mean == pytest.approx(3.7, abs=1e-12)
    report = model.integrate_uncertainty(
        gpr_optim.BQMeasure.Gaussian, lower, upper, gaussian_mean, covariance
    )
    assert report.mean == pytest.approx(3.7, abs=1e-12)
    assert report.measure_mass == 1.0
    assert report.variance >= 0.0


def test_affine_basis_integrates_an_affine_function_exactly():
    model = gpr_optim.BayesianQuadrature(_config())
    model.set_basis(gpr_optim.BQBasis.Affine)
    model.train(np.array([[0.1], [0.4], [0.9]]), np.array([1.3, 1.9, 2.9]), np.zeros(3))
    mean, variance, _ = model.integrate_measure(
        gpr_optim.BQMeasure.Gaussian,
        np.array([0.0]),
        np.array([1.0]),
        np.array([0.5]),
        np.array([[0.04]]),
    )
    assert mean == pytest.approx(2.1, abs=1e-12)
    assert variance >= 0.0


def test_append_and_fit_hyperparameters_report_their_results():
    config = _config(magn_sigma2=1.0, lengthscale=0.4)
    model = gpr_optim.BayesianQuadrature(config)
    model.train(
        np.array([[0.0], [0.3], [0.6]]), np.array([0.0, 0.09, 0.36]), np.full(3, 1e-8)
    )
    model.append(np.array([[0.9], [1.0]]), np.array([0.81, 1.0]), np.full(2, 1e-8))
    assert model.n_observations == 5
    assert model.lengthscales == [0.4]
    mean, _ = _predict(model, 1.0)
    assert mean == pytest.approx(1.0, abs=1e-5)
    report = model.fit_hyperparameters(gpr_optim.BQHyperMode.ML)
    assert report["n_lengthscales"] == 1
    assert report["failed_trials"] == 0
    assert report["lengthscales"] == model.lengthscales
    assert report["signal_variance"] == model.magn_sigma2
    assert np.isfinite(report["objective"])
    model.append(np.array([[0.5]]), np.array([0.25]), np.array([1e-8]), refit=True)
    assert model.n_observations == 6
    with pytest.raises(InvalidArgumentError):
        model.append(np.array([[0.5]]), np.array([]), np.array([0.0]))
    assert model.n_observations == 6


def test_batch_selection_agrees_with_candidate_reductions():
    model = gpr_optim.BayesianQuadrature(_config(use_prior_mean=True))
    model.train(np.array([[0.1], [0.9]]), np.array([0.2, 0.4]), np.full(2, 1e-6))
    lower, upper = np.array([0.0]), np.array([1.0])
    candidates = np.array([[0.15], [0.5], [0.52], [0.95]])
    reductions = model.candidate_variance_reduction(lower, upper, candidates)
    selected, steps = model.select_batch_candidates(lower, upper, candidates, None, 2)
    best = int(np.argmax(reductions))
    assert selected[0] == best
    assert steps[0] == pytest.approx(reductions[best], abs=1e-12)
    assert selected[1] != selected[0]
    assert 0.0 <= steps[1] <= steps[0] + 1e-12


def test_cumulative_loo_and_integrals_are_reachable():
    model = gpr_optim.BayesianQuadrature(_config(use_prior_mean=True))
    points = np.array([[0.0], [0.25], [0.5], [0.75], [1.0]])
    model.train(
        points,
        np.array([-0.6, -0.1, 0.4, 0.9, 1.4]),
        np.array([0.0, 1e-4, 2e-4, 1e-4, 0.0]),
    )
    lower, upper = np.array([0.0]), np.array([1.0])
    mean, variance = model.integrate(lower, upper)
    report = model.integrate_report(lower, upper)
    assert report.mean == mean
    assert report.variance == pytest.approx(variance, abs=1e-15)
    limits = np.array([[0.25], [0.75], [1.0]])
    means, covariance = model.integrate_cumulative(lower, limits)
    assert means.shape == (3,)
    assert covariance.shape == (3, 3)
    assert covariance[2, 2] == pytest.approx(variance, abs=1e-10)
    draws = model.sample_cumulative(lower, limits, 4, seed=7)
    assert draws.shape == (4, 3)
    assert np.array_equal(draws, model.sample_cumulative(lower, limits, 4, seed=7))
    summary = model.calibrate_loo(0.9)
    assert summary["components"] == 5
    scale, scores = model.calibrate_loo_scores(0.9)
    assert len(scores) == 5
    assert np.isfinite(scale)


def test_negative_sizes_raise_invalid_argument_error():
    model = _scenario()
    lower = np.array([0.0])
    limits = np.array([[0.5], [1.0]])
    with pytest.raises(InvalidArgumentError):
        model.sample_cumulative(lower, limits, -1)
    with pytest.raises(InvalidArgumentError):
        model.select_batch_candidates(lower, np.array([1.0]), limits, None, -2)


def test_explicit_box_is_stored_and_checked_for_appended_rows():
    model = gpr_optim.BayesianQuadrature(_config(use_prior_mean=True))
    x = np.array([[0.2], [0.5], [0.8]])
    lower, upper = np.array([0.0]), np.array([2.0])
    model.train_bounded(x, np.full(3, 3.7), np.zeros(3), lower, upper)
    assert model.n_observations == 3
    mean, _ = model.integrate(lower, upper)
    assert mean == pytest.approx(7.4, abs=1e-12)
    with pytest.raises(InvalidArgumentError):
        model.append(np.array([[2.5]]), np.array([3.7]), np.array([0.0]))
    assert model.n_observations == 3
    with pytest.raises(InvalidArgumentError):
        model.train_bounded(
            np.array([[2.5]]), np.array([1.0]), np.array([0.0]), lower, upper
        )


def test_handle_queries_and_lifetime():
    model = gpr_optim.BayesianQuadrature(_config(dimension=3, ard=True))
    assert model.dimension == 3
    assert model.n_lengthscales == 3
    assert model.n_observations == 0
    del model
