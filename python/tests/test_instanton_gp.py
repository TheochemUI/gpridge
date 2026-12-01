# SPDX-License-Identifier: MIT
"""Posterior Hessians differentiate the fitted instanton GP mean."""

import numpy as np
import pytest

from gpridge.instanton import cokriging, manifold_ef


def test_manifold_energy_force_self_check():
    errors = manifold_ef._self_test()
    assert errors["energy"] < 1e-8
    assert errors["gradient"] < 1e-8
    assert errors["hessian"] < 1e-6
    assert np.all(np.isfinite(errors["std"]))


def test_manifold_keeps_the_first_observation_at_a_duplicate_geometry():
    model = manifold_ef.ManifoldEnergyForce(2)
    assert model.marginal(0.5) == -np.inf
    assert model.add([], [], []) == 0
    model.set_length_scale(0.7)
    mean, gradient, _, std = model.posterior([[0.0, 0.0]], variance=True)
    np.testing.assert_array_equal(mean, [0.0])
    np.testing.assert_array_equal(gradient, [[0.0, 0.0]])
    np.testing.assert_array_equal(std, [np.inf])

    points = [[0.0, 0.0], [0.0, 0.0], [0.2, -0.1]]
    with pytest.raises(ValueError, match="observation batches must match"):
        model.add(points, [1.0], np.zeros((3, 2)))
    assert model.add(points, [1.0, 9.0, 0.5], np.zeros((3, 2))) == 2
    np.testing.assert_array_equal(model.energy, [1.0, 0.5])
    model.set_length_scale(0.8)
    likelihood = model.log_marginal
    model.set_length_scale(0.8)
    assert model.log_marginal == likelihood
    prediction = model.posterior([], hessian=True, variance=True)
    assert [value.shape for value in prediction] == [(0,), (0, 2), (0, 2, 2), (0,)]


def test_cokriging_fourth_order_covariance_self_check():
    result = cokriging.check_fourth_order()
    assert result["identity_failed"] == 0
    assert result["fd_ok"]


def test_cokriging_hessian_matches_posterior_energy_self_check():
    assert cokriging.check_posterior_mean(step=1e-4) < 1e-6


def test_cokriging_empty_data_has_no_marginal_likelihood():
    model = cokriging.JointEFH(2)
    assert model.log_marginal(0.5, 1e-6, 1e-6, 1e-6) == (-np.inf, None)
    with pytest.raises(np.linalg.LinAlgError, match="marginal search failed"):
        model.fit([0.5], [1e-6])
    for predict in (model.predict_hessian, model.predict_gradient):
        with pytest.raises(RuntimeError, match="fit first"):
            predict([[0.0, 0.0]])


@pytest.mark.parametrize("length_scale", [0.5, 0.8, 1.4])
def test_cokriging_hessian_differentiates_fitted_gradient(length_scale):
    z = np.random.default_rng(1).normal(size=(3, 2))
    scale = 0.8
    energy = np.exp(-0.5 * np.sum(z * z, axis=1) / scale**2)
    gradient = -energy[:, None] * z / scale**2
    hessian = energy[:, None, None] * (
        z[:, :, None] * z[:, None, :] / scale**4 - np.eye(2) / scale**2
    )
    model = cokriging.JointEFH(2)
    model.add_ef(z, energy, gradient)
    direction = np.array([1.0, 0.0])
    model.add_form(0, direction, direction, hessian[0, 0, 0])
    model.fit([length_scale], [1e-8])

    queries = np.array([[0.2, -0.1], [-0.3, 0.25]])
    predicted = model.predict_hessian(queries)
    step = 1e-5
    differentiated = np.empty_like(predicted)
    for column in range(2):
        offset = np.eye(2)[column] * step
        differentiated[:, :, column] = (
            model.predict_gradient(queries + offset)
            - model.predict_gradient(queries - offset)
        ) / (2.0 * step)
    np.testing.assert_allclose(predicted, differentiated, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(
        predicted, predicted.transpose(0, 2, 1), rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(
        model.predict_hessian(z)[0, 0, 0], hessian[0, 0, 0], rtol=0.0, atol=1e-6
    )
