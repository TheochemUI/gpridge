# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The scalar surrogate and the parameter search through the C ABI."""

import numpy as np
import pytest

import gpr_optim
from gpr_optim import BQBasis, BQKernel, ParameterSearch, PsearchAxis, ScalarSurrogate
from gpr_optim.errors import (
    InvalidArgumentError,
    NotTrainedError,
    UnsupportedError,
)


def wave(x):
    return np.sin(6.0 * x)


@pytest.fixture()
def rows():
    x = np.linspace(0.0, 1.0, 12).reshape(-1, 1)
    return x, wave(x[:, 0])


def test_names_are_exported():
    for name in ("ScalarSurrogate", "ParameterSearch", "PsearchAxis"):
        assert name in gpr_optim.__all__
    assert PsearchAxis.Linear.value == 0
    assert PsearchAxis.Log.value == 1
    assert PsearchAxis.Integer.value == 2


def test_surrogate_observes_fits_and_predicts(rows):
    x, y = rows
    model = ScalarSurrogate(1, BQKernel.Matern52Isotropic)
    assert model.dimension == 1
    assert model.n_observations == 0
    with pytest.raises(NotTrainedError):
        model.fit()
    with pytest.raises(NotTrainedError):
        model.predict(x)
    model.set_hyperparameters(np.array([0.3]), 1.0, 0.5)
    noise = np.full(12, 1e-6)
    noise[5] = 0.25
    model.observe(x[:6], y[:6], noise[:6])
    model.observe(x[6:], y[6:], noise[6:])
    assert model.n_observations == 12
    with pytest.raises(InvalidArgumentError):
        model.observe(x[:1], y[:1])
    likelihood = model.fit()
    assert np.isfinite(likelihood)
    mean, latent = model.predict(x)
    assert mean.shape == (12,)
    assert abs(mean[2] - y[2]) < 1e-3
    assert latent[2] < 5e-3
    assert latent[5] > latent[2]
    noisy_mean, noisy = model.predict(x, query_noise_var=0.04)
    np.testing.assert_allclose(noisy_mean, mean)
    np.testing.assert_allclose(noisy**2, latent**2 + 0.04, atol=1e-12)
    with pytest.raises(InvalidArgumentError):
        model.predict(np.zeros((1, 2)))


def test_surrogate_fits_hyperparameters_and_a_mean(rows):
    x, y = rows
    model = ScalarSurrogate(1)
    scales, signal, noise = model.hyperparameters()
    assert scales.tolist() == [1.0]
    assert signal == 1.0
    assert noise == 1e-8
    model.set_hyperparameters(np.array([2.0]), noise_variance=0.1)
    model.observe(x, y + 5.0)
    before = model.fit()
    model.set_mean_basis(BQBasis.Constant)
    after = model.fit(optimize=True, n_starts=4)
    assert after > before
    _, _, fitted_noise = model.hyperparameters()
    assert fitted_noise < 0.1
    mean, _ = model.predict(np.array([[0.4]]))
    assert abs(mean[0] - (wave(0.4) + 5.0)) < 0.05
    model.set_kernel(BQKernel.SE)
    with pytest.raises(NotTrainedError):
        model.predict(x)
    with pytest.raises(UnsupportedError):
        model.set_kernel(BQKernel.Matern32Product)
    with pytest.raises(InvalidArgumentError):
        model.set_mean_basis(BQBasis.FollowConfig)
    with pytest.raises(InvalidArgumentError):
        model.fit(optimize=True, n_starts=0)
    with pytest.raises(InvalidArgumentError):
        model.set_hyperparameters(np.array([-1.0]))
    with pytest.raises(InvalidArgumentError):
        ScalarSurrogate(0)
    with pytest.raises(UnsupportedError):
        ScalarSurrogate(1, BQKernel.Matern52Product)


def test_search_proposes_batches_on_discrete_axes():
    def loss(point):
        return 0.05 * (point[0] - 7.0) ** 2 + (np.log2(point[1]) - 3.0) ** 2

    search = ParameterSearch(
        np.array([1.0, 1.0]),
        np.array([20.0, 32.0]),
        [PsearchAxis.Integer, PsearchAxis.Linear],
        BQKernel.Matern52Isotropic,
    )
    assert search.dimension == 2
    divisors = np.array([1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    with pytest.raises(InvalidArgumentError):
        search.set_allowed_values(5, divisors)
    search.set_allowed_values(1, divisors)
    with pytest.raises(NotTrainedError):
        search.best()
    seen = []
    for _ in range(10):
        batch = search.propose(4)
        assert batch.shape == (4, 2)
        assert np.all(batch[:, 0] == np.round(batch[:, 0]))
        assert np.all(np.isin(batch[:, 1], divisors))
        values = np.array([loss(point) for point in batch])
        seen.extend(values.tolist())
        search.observe(batch, values)
    with pytest.raises(InvalidArgumentError):
        search.set_allowed_values(1, divisors)
    best, best_loss = search.best()
    assert best_loss == min(seen)
    assert best_loss == loss(best)
    assert best_loss <= 0.2
    assert search.propose().shape == (1, 2)
    with pytest.raises(InvalidArgumentError):
        search.propose(0)
    with pytest.raises(InvalidArgumentError):
        search.observe(np.array([[3.0, 4.0]]), np.array([np.nan]))
    with pytest.raises(InvalidArgumentError):
        ParameterSearch(np.array([1.0]), np.array([0.0]))
    with pytest.raises(UnsupportedError):
        ParameterSearch(
            np.array([0.0]), np.array([1.0]), kernel=BQKernel.Matern32Product
        )


def test_search_uses_constraints_and_the_noisy_incumbent():
    # Five replicates per grid point with zero-mean residuals, a constraint
    # that is feasible from 0.25 upwards, one run at 0.3 that came out 0.4
    # below the truth, and one failed run.
    residuals = np.array([-0.1, -0.05, 0.0, 0.05, 0.1])
    grid = np.repeat(0.1 * np.arange(11), 5)
    x = np.concatenate([grid, [0.3, 0.05]])
    y = np.concatenate(
        [(grid - 0.7) ** 2 + np.tile(residuals, 11), [0.16 - 0.4, np.nan]]
    )
    constraint = 0.25 - x
    constraint[-1] = 0.2
    search = ParameterSearch(np.array([0.0]), np.array([1.0]), noisy=True)
    search.observe(
        x.reshape(-1, 1), y, noise_var=np.full(len(y), 0.01), constraint=constraint
    )
    best, best_loss = search.best()
    assert abs(best[0] - 0.7) <= 0.1 + 1e-9
    assert -0.05 < best_loss < 0.05
    batch = search.propose(3)
    assert batch.shape == (3, 1)
    assert np.all(batch[:, 0] > 0.2)
