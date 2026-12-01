"""The free-energy surrogate binding against the double well.

F = (x^2 - 1)^2 + y^2 has minima at (+-1, 0) and an index-one saddle at the
origin, with Hessians diag(8, 2) and diag(-4, 2).
"""

import math

import numpy as np
import pytest

from gpridge import FreeEnergySurrogate, _core
from gpridge.errors import (
    InvalidArgumentError,
    NotConvergedError,
    NotTrainedError,
    UnsupportedError,
)
from gpridge.fes import RateReport, noise_from_weights


def well(s):
    x, y = s[:, 0], s[:, 1]
    return (x**2 - 1.0) ** 2 + y**2


def well_gradient(s):
    x, y = s[:, 0], s[:, 1]
    return np.column_stack([4.0 * x * (x**2 - 1.0), 2.0 * y])


@pytest.fixture(scope="module")
def grid():
    xs, ys = np.meshgrid(np.linspace(-1.5, 1.5, 7), np.linspace(-1.0, 1.0, 5))
    return np.column_stack([xs.ravel(), ys.ravel()])


@pytest.fixture(scope="module")
def trained(grid):
    fes = FreeEnergySurrogate(2)
    fes.train(
        grid,
        well(grid),
        F_noise_var=np.full(len(grid), 1e-6),
        grad_F=well_gradient(grid),
        grad_noise_var=np.full(grid.shape, 1e-6),
    )
    return fes


PATH = np.column_stack([np.linspace(-1.0, 1.0, 9), np.zeros(9)])


def test_config_defaults_come_from_the_library():
    config = _core.FESConfig()
    assert config.kernel == _core.BQKernel.SE
    assert config.ard == 0
    assert config.struct_size > 0
    rate = _core.FESRateConfig()
    assert rate.posterior_samples == 2048
    assert rate.seed == 0
    assert rate.credible_mass == 0.95
    assert rate.beta == 0.0
    assert rate.saddle_tolerance == 1e-6


def test_untrained_surrogate_reports_its_shape_and_refuses_to_predict():
    fes = FreeEnergySurrogate(3, ard=True)
    assert fes.dimension == 3
    assert fes.n_observations == 0
    with pytest.raises(NotTrainedError):
        fes.predict(np.zeros((1, 3)))


def test_invalid_construction_raises_the_library_error():
    with pytest.raises(InvalidArgumentError):
        FreeEnergySurrogate(0)
    config = _core.FESConfig()
    config.kernel = _core.BQKernel.Matern52Product
    with pytest.raises(UnsupportedError):
        _core.FreeEnergySurrogate(2, config)


def test_prediction_recovers_values_gradients_and_a_small_variance(trained):
    query = np.array([[-0.7, 0.2], [0.3, -0.4], [1.1, 0.6]])
    F, grad, var = trained.predict(query, with_gradient=True, with_variance=True)
    assert trained.n_observations == 35
    np.testing.assert_allclose(F, well(query), atol=2e-2)
    np.testing.assert_allclose(grad, well_gradient(query), atol=5e-2)
    assert grad.shape == (3, 2)
    assert np.all(var >= 0.0) and np.all(var < 1e-3)
    values_only, no_grad, no_var = trained.predict(query)
    assert no_grad is None and no_var is None
    np.testing.assert_array_equal(values_only, F)


def test_masked_gradient_rows_are_not_read(grid):
    gradients = well_gradient(grid)
    present = np.ones(len(grid), dtype=bool)
    present[::2] = False
    corrupted = gradients.copy()
    corrupted[~present] = 1e6
    results = []
    for g in (gradients, corrupted):
        fes = FreeEnergySurrogate(2, max_iter=0, signal_variance=1.0)
        fes.train(
            grid,
            well(grid),
            F_noise_var=np.full(len(grid), 1e-6),
            grad_F=g,
            grad_noise_var=np.full(grid.shape, 1e-6),
            grad_present=present,
        )
        results.append(fes.predict(PATH)[0])
    np.testing.assert_array_equal(results[0], results[1])


def test_wrapper_checks_shapes_before_the_library(grid, trained):
    with pytest.raises(ValueError, match="shape"):
        trained.predict(np.zeros((2, 3)))
    with pytest.raises(ValueError, match="grad_noise_var"):
        trained.train(grid, well(grid), grad_F=well_gradient(grid))
    with pytest.raises(ValueError, match="grad_present"):
        trained.train(
            grid,
            well(grid),
            grad_F=well_gradient(grid),
            grad_noise_var=np.full(grid.shape, 1e-6),
            grad_present=np.full(len(grid), 2),
        )
    assert trained.n_observations == 35


def test_failed_train_keeps_the_previous_posterior(grid, trained):
    before = trained.predict(PATH)[0]
    noise = np.full(len(grid), 1e-6)
    noise[0] = -1.0
    with pytest.raises(InvalidArgumentError):
        trained.train(grid, well(grid), F_noise_var=noise)
    np.testing.assert_array_equal(trained.predict(PATH)[0], before)


def test_energy_only_training_rejects_unmatched_gradient_metadata(grid):
    fes = FreeEnergySurrogate(2)
    values = well(grid)
    fes.train(grid, values, F_noise_var=np.full(len(grid), 1e-6))
    assert fes.n_observations == len(grid)
    before, _, _ = fes.predict(grid)
    np.testing.assert_allclose(before, values, atol=2e-2)

    noise = np.full(grid.shape, 1e-6)
    for options, message in (
        ({"grad_noise_var": noise}, "need grad_F"),
        (
            {"grad_F": well_gradient(grid[:-1]), "grad_noise_var": noise},
            "one row per point",
        ),
        (
            {
                "grad_F": well_gradient(grid),
                "grad_noise_var": noise,
                "grad_present": np.ones((len(grid), 1), dtype=bool),
            },
            "grad_present must have shape",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            fes.train(grid, values, **options)
        np.testing.assert_array_equal(fes.predict(grid)[0], before)


def test_rate_report_brackets_the_kramers_langer_rate(trained):
    report = trained.rate_path(
        PATH, 0, 8, beta=4.0, diffusion=[1.0, 1.0], posterior_samples=512, seed=5
    )
    assert isinstance(report, RateReport)
    assert report.samples_requested == 512
    assert report.samples_accepted >= 461
    assert report.barrier_lower <= 1.0 <= report.barrier_upper
    analytic = 4.0 * 4.0 / (2.0 * math.pi) * math.sqrt(2.0) * math.exp(-4.0)
    assert report.rate_mean == pytest.approx(analytic, rel=0.15)
    assert report.rate_lower <= report.rate_mean <= report.rate_upper
    assert report.saddle_gradient_norm <= 1e-6
    again = trained.rate_path(
        PATH, 0, 8, beta=4.0, diffusion=[1.0, 1.0], posterior_samples=512, seed=5
    )
    assert again == report


def test_rate_without_a_saddle_does_not_converge(trained):
    uphill = np.array([[-1.0, 0.0], [-1.0, 0.4], [-1.0, 0.8]])
    with pytest.raises(NotConvergedError):
        trained.rate_path(
            uphill, 0, 2, beta=4.0, diffusion=[1.0, 1.0], posterior_samples=64
        )
    with pytest.raises(InvalidArgumentError):
        trained.rate_path(PATH, 0, 8, beta=0.0, diffusion=[1.0, 1.0])


def test_rate_takes_one_diffusion_per_variable(trained):
    unit = trained.rate_path(PATH, 0, 8, beta=4.0, diffusion=[1.0, 1.0], seed=5)
    anisotropic = trained.rate_path(PATH, 0, 8, beta=4.0, diffusion=[3.0, 0.25], seed=5)
    assert anisotropic.rate_mean == pytest.approx(3.0 * unit.rate_mean, rel=1e-3)
    with pytest.raises(ValueError):
        trained.rate_path(PATH, 0, 8, beta=4.0, diffusion=1.0)
    with pytest.raises(InvalidArgumentError):
        trained.rate_path(PATH, 0, 8, beta=4.0, diffusion=[1.0, 0.0])


def test_grad_F_is_the_gradient_and_a_mean_force_is_negated():
    # F = x^2 from its values at +-1 and one gradient at 0.5, where the mean
    # force is -2x = -1.
    s = np.array([[-1.0], [0.5], [1.0]])
    mean_force = np.array([[0.0], [-1.0], [0.0]])
    fes = FreeEnergySurrogate(1, noise_variance=1e-8, jitter_variance=1e-8)
    fes.train(
        s,
        s[:, 0] ** 2,
        grad_F=-mean_force,
        grad_noise_var=np.full(s.shape, 1e-8),
        grad_present=[False, True, False],
    )
    step = 1e-4
    F, grad, _ = fes.predict([[0.5 - step], [0.5], [0.5 + step]], with_gradient=True)
    assert (F[2] - F[0]) / (2.0 * step) == pytest.approx(1.0, abs=1e-3)
    assert grad[1, 0] == pytest.approx(1.0, abs=1e-3)


def test_noise_from_weights_scales_as_the_inverse_weight():
    np.testing.assert_allclose(
        noise_from_weights([4.0, 2.0, 1.0, 1e-6], 0.01, 0.1), [0.01, 0.02, 0.04, 0.1]
    )
    with pytest.raises(InvalidArgumentError):
        noise_from_weights([1.0, -1.0], 0.01, 0.1)


def test_noise_from_weights_rejects_a_weight_matrix():
    with pytest.raises(ValueError, match="weights must be one-dimensional"):
        noise_from_weights([[0.25, 0.75]], 0.01, 0.1)


def test_gradient_noise_follows_the_unit_of_each_variable(grid):
    factor = 50.0
    scaled = grid * np.array([1.0, factor])
    grad = well_gradient(grid)
    query = np.array([[0.3, 0.4], [-0.7, -0.2]])
    # Unfitted, the two surrogates differ only by rounding. A fit stops on a
    # step tolerance along a nearly flat y length scale, so tightly
    # converged fits agree to about 1e-6.
    for max_iter, tolerance in ((0, 1e-7), (400, 1e-6)):
        means = []
        for points, gradients, noise, at in (
            (grid, grad, np.full(grid.shape, 1e-4), query),
            (
                scaled,
                grad / np.array([1.0, factor]),
                np.full(grid.shape, 1e-4) / np.array([1.0, factor**2]),
                query * np.array([1.0, factor]),
            ),
        ):
            fes = FreeEnergySurrogate(
                2, ard=True, max_iter=max_iter, tol_func=1e-12, tol_sol=1e-12
            )
            fes.train(
                points,
                well(grid),
                F_noise_var=np.full(len(grid), 1e-4),
                grad_F=gradients,
                grad_noise_var=noise,
            )
            means.append(fes.predict(at)[0])
        np.testing.assert_allclose(means[1], means[0], rtol=tolerance, atol=tolerance)


def test_gradient_noise_variance_needs_one_entry_per_variable(grid):
    with pytest.raises(ValueError):
        FreeEnergySurrogate(2, gradient_noise_variance=[1e-4])
    with pytest.raises(InvalidArgumentError):
        FreeEnergySurrogate(2, gradient_noise_variance=[1e-4, -1.0])
    loose = FreeEnergySurrogate(2, gradient_noise_variance=[1e-6, 1e2])
    loose.train(
        grid,
        well(grid),
        F_noise_var=np.full(len(grid), 1e-6),
        grad_F=well_gradient(grid),
        grad_noise_var=np.full(grid.shape, 1e-6),
    )
    default = FreeEnergySurrogate(2)
    default.train(
        grid,
        well(grid),
        F_noise_var=np.full(len(grid), 1e-6),
        grad_F=well_gradient(grid),
        grad_noise_var=np.full(grid.shape, 1e-6),
    )
    at = np.array([[0.3, 0.55]])
    assert loose.predict(at)[0][0] != default.predict(at)[0][0]
