# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""A cleared posterior weight vector is rebuilt by the predict paths."""

from __future__ import annotations

import numpy as np
import pytest

import gpridge

RADII = np.array([0.80, 0.90, 1.00, 1.10, 1.20, 1.30])
QUERY = np.array([[0.0, 0.0, 0.0, 1.55, 0.0, 0.0]])


def _configuration() -> gpridge.AtomsConfiguration:
    config = gpridge.AtomsConfiguration()
    config.positions = np.array([[0.0, 0.0, 0.0, 0.9, 0.0, 0.0]])
    config.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    config.id = np.arange(2, dtype=np.uint32).reshape(1, -1)
    config.atomic_nrs = np.ones((1, 2), dtype=np.int32)
    gpridge.initialize_atoms_config(
        config,
        np.zeros(2, dtype=np.uint32),
        config.positions.copy(),
        -1.0,
        1,
    )
    return config


def _observation() -> gpridge.Observation:
    observation = gpridge.Observation()
    observation.R = np.zeros((RADII.size, 6))
    observation.R[:, 3] = RADII
    displacement = RADII - 1.0
    observation.E = (0.5 * displacement**2).reshape(-1, 1)
    observation.G = np.zeros((RADII.size, 6))
    observation.G[:, 3] = displacement
    return observation


def _fitted_model() -> gpridge.GaussianProcessRegression:
    observation = _observation()
    config = _configuration()
    parameters = gpridge.default_gpr_parameters()
    parameters.update(
        gp_sigma2=0.0,
        jitter_sigma2=1.0e-10,
        sigma2=1.0e-4,
        magnSigma2=1.0,
        constSigma2=0.0,
        max_iter=0,
        report_level=0,
    )
    model = gpridge.GaussianProcessRegression()
    model.initialize(parameters, config)
    model.set_hssvd_backend(True)
    model.set_hyperparameters(observation, config)
    model.set_magn_sigma2(1.0)
    model.set_length_scales([1.0])
    model.set_noise_sigma2(1.0e-4)
    model.optimize(observation)
    return model


def _clear_weights(model, length):
    model.set_length_scales([float("nan")])
    energy, gradient = model.predict(QUERY)
    assert not np.isfinite(energy).all()
    assert not np.isfinite(gradient).all()
    with pytest.raises(gpridge.NotTrainedError):
        model.get_alpha()
    model.set_length_scales(length)


def test_predict_rebuilds_after_weights_are_cleared():
    model = _fitted_model()
    reference = _fitted_model()
    length = model.get_length_scales()
    assert reference.get_length_scales() == length

    ref_energy, ref_gradient = reference.predict(QUERY)
    ref_variance = reference.predict_variance(QUERY)
    ref_full = reference.predict_full(QUERY)
    ref_batch = reference.predict_batch(QUERY, with_variance=True)
    direction = np.zeros(6)
    direction[3] = 1.0
    ref_action = reference.predict_hessian_action(QUERY.reshape(-1), direction)

    _clear_weights(model, length)
    energy, gradient = model.predict(QUERY)
    np.testing.assert_allclose(energy, ref_energy, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(gradient, ref_gradient, rtol=1e-8, atol=1e-8)
    energy_again, gradient_again = model.predict(QUERY)
    np.testing.assert_allclose(energy_again, ref_energy, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(gradient_again, ref_gradient, rtol=1e-8, atol=1e-8)

    _clear_weights(model, length)
    variance = model.predict_variance(QUERY)
    np.testing.assert_allclose(variance[0], ref_variance[0], rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(variance[1], ref_variance[1], rtol=1e-8, atol=1e-8)

    _clear_weights(model, length)
    full = model.predict_full(QUERY)
    for got, want in zip(full, ref_full, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-8)

    _clear_weights(model, length)
    batch = model.predict_batch(QUERY, with_variance=True)
    for got, want in zip(batch, ref_batch, strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-8)

    _clear_weights(model, length)
    action = model.predict_hessian_action(QUERY.reshape(-1), direction)
    np.testing.assert_allclose(action, ref_action, rtol=1e-8, atol=1e-8)


# Untouched fit at length 1, query bond 1.55. The interval is the certified
# enclosure of that fit, not a value copied from a cleared model.
_UNTOUCHED_ENERGY = 0.08094159074444383
_UNTOUCHED_INTERVAL = (5.7153379056102493e-08, 5.715344718331187e-08)


def test_energy_variance_interval_rebuilds_after_weights_are_cleared():
    model = _fitted_model()
    reference = _fitted_model()
    length = model.get_length_scales()
    ref_energy, _ = reference.predict(QUERY)
    ref_lower, ref_upper = reference.predict_energy_variance_interval(QUERY)
    np.testing.assert_allclose(ref_energy, [[_UNTOUCHED_ENERGY]], rtol=1e-6, atol=0)
    np.testing.assert_allclose(ref_lower, [_UNTOUCHED_INTERVAL[0]], rtol=1e-6, atol=0)
    np.testing.assert_allclose(ref_upper, [_UNTOUCHED_INTERVAL[1]], rtol=1e-6, atol=0)

    _clear_weights(model, length)
    lower, upper = model.predict_energy_variance_interval(QUERY)
    np.testing.assert_allclose(lower, ref_lower, rtol=0, atol=0)
    np.testing.assert_allclose(upper, ref_upper, rtol=0, atol=0)


def test_prediction_factors_rebuild_after_weights_are_cleared():
    model = _fitted_model()
    reference = _fitted_model()
    length = model.get_length_scales()
    ref_energy, ref_scale, ref_mean, ref_design, ref_weights = (
        reference.prediction_factors(QUERY.reshape(-1))
    )
    np.testing.assert_allclose(ref_energy, _UNTOUCHED_ENERGY, rtol=1e-6, atol=0)

    _clear_weights(model, length)
    energy, scale, mean, design, weights = model.prediction_factors(QUERY.reshape(-1))
    np.testing.assert_allclose(energy, ref_energy, rtol=0, atol=0)
    np.testing.assert_allclose(scale, ref_scale, rtol=0, atol=0)
    np.testing.assert_allclose(mean, ref_mean, rtol=0, atol=0)
    np.testing.assert_allclose(design, ref_design, rtol=0, atol=0)
    np.testing.assert_allclose(weights, ref_weights, rtol=0, atol=0)


def test_posterior_reads_rebuild_after_weights_are_cleared():
    model = _fitted_model()
    reference = _fitted_model()
    length = model.get_length_scales()
    ref_variance = reference.posterior_variance_batch(QUERY)
    ref_hessian = reference.mean_hessian_batch(QUERY)

    _clear_weights(model, length)
    variance = model.posterior_variance_batch(QUERY)
    for got, want in zip(variance[:2], ref_variance[:2], strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-12)
    _clear_weights(model, length)
    hessian = model.mean_hessian_batch(QUERY)
    np.testing.assert_allclose(hessian[0], ref_hessian[0], rtol=1e-8, atol=1e-12)


def test_noise_floor_rebuilds_after_weights_are_cleared():
    model = _fitted_model()
    reference = _fitted_model()
    length = model.get_length_scales()
    ref = reference.noise_floor_report()
    _clear_weights(model, length)
    got = model.noise_floor_report()
    np.testing.assert_allclose(
        got.sigma2_requested, ref.sigma2_requested, rtol=0, atol=0
    )
    np.testing.assert_allclose(got.sigma2_floored, ref.sigma2_floored, rtol=0, atol=0)
    np.testing.assert_allclose(got.certificate_gap, ref.certificate_gap, rtol=0, atol=0)
    np.testing.assert_allclose(got.sigma2_interval, ref.sigma2_interval, rtol=0, atol=0)
    assert got.floor_active == ref.floor_active
    assert got.certified == ref.certified
