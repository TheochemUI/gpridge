# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""Differential check of the Sexpat GP posterior against scikit-learn."""

from __future__ import annotations

import gpr_optim
import numpy as np
import pytest

pytest.importorskip("sklearn")

from sklearn.gaussian_process import GaussianProcessRegressor  # noqa: E402
from sklearn.gaussian_process.kernels import Kernel  # noqa: E402

RADII = np.array([0.8, 1.1, 1.6])
QUERY_RADIUS = np.array([1.3])
JITTER = 1.0e-6
# The likelihood noise at 100 times the jitter and at the jitter.
NOISE_LEVELS = (1.0e-4, 1.0e-6)


class _DiatomicDerivativeRBF(Kernel):
    """RBF on z=sqrt(2)/r, including Cartesian derivative channels.

    The Sexpat squared distance adds 2 (1/r - 1/r')^2 / l^2 for each atom pair,
    which equals (z - z')^2 / l^2.
    """

    def __init__(self, magnitude: float, length: float):
        self.magnitude = magnitude
        self.length = length

    @staticmethod
    def _coordinate(row: np.ndarray) -> tuple[float, float]:
        radius = float(row[0])
        channel = int(row[1])
        z = np.sqrt(2.0) / radius
        if channel == 1:
            return z, np.sqrt(2.0) / radius**2
        if channel == 4:
            return z, -np.sqrt(2.0) / radius**2
        return z, 0.0

    def __call__(self, x, y=None, eval_gradient=False):
        if eval_gradient:
            raise ValueError("fixed reference kernel has no fitted parameters")
        y = x if y is None else y
        result = np.empty((x.shape[0], y.shape[0]))
        for i, left in enumerate(x):
            zl, jl = self._coordinate(left)
            left_channel = int(left[1])
            for j, right in enumerate(y):
                zr, jr = self._coordinate(right)
                right_channel = int(right[1])
                delta = zl - zr
                kernel = self.magnitude * np.exp(-0.5 * (delta / self.length) ** 2)
                if left_channel == 0 and right_channel == 0:
                    value = kernel
                elif left_channel == 0:
                    value = kernel * delta * jr / self.length**2
                elif right_channel == 0:
                    value = -kernel * delta * jl / self.length**2
                else:
                    value = (
                        kernel
                        * jl
                        * jr
                        * (1.0 / self.length**2 - delta**2 / self.length**4)
                    )
                result[i, j] = value
        return result

    def diag(self, x):
        return np.diag(self(x))

    def is_stationary(self):
        return False


def _atoms_configuration(radius: float):
    config = gpr_optim.AtomsConfiguration()
    config.positions = np.array([[0.0, 0.0, 0.0, radius, 0.0, 0.0]])
    config.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    config.id = np.arange(2, dtype=np.uint32).reshape(1, -1)
    config.atomic_nrs = np.ones((1, 2), dtype=np.int32)
    gpr_optim.initialize_atoms_config(
        config,
        np.zeros(2, dtype=np.uint32),
        config.positions.copy(),
        -1.0,
        1,
    )
    return config


def _positions(radii: np.ndarray) -> np.ndarray:
    result = np.zeros((radii.size, 6))
    result[:, 3] = radii
    return result


def _augmented_inputs(radii: np.ndarray) -> np.ndarray:
    # GPRidge orders observations as every energy, then each Cartesian
    # gradient component for every geometry.
    return np.array(
        [(radius, channel) for channel in range(7) for radius in radii],
        dtype=float,
    )


def _forward_error_bound(matrix: np.ndarray) -> float:
    unit_roundoff = np.finfo(float).eps / 2.0
    product = matrix.shape[0] * unit_roundoff
    gamma = product / (1.0 - product)
    amplified = np.linalg.cond(matrix) * gamma
    return amplified / (1.0 - amplified)


def _observation() -> gpr_optim.Observation:
    observation = gpr_optim.Observation()
    observation.R = _positions(RADII)
    # The energies average to zero, the constant prior mean that GPRidge
    # subtracts, so the zero-mean reference needs no offset.
    observation.E = np.array([[-1.0], [0.25], [0.75]])
    observation.G = np.zeros((RADII.size, 6))
    observation.G[:, 0] = [0.4, -0.2, 0.1]
    observation.G[:, 3] = -observation.G[:, 0]
    return observation


def _fitted_model(hssvd: bool, noise: float):
    observation = _observation()
    parameters = gpr_optim.default_gpr_parameters()
    parameters.update(
        gp_sigma2=0.0,
        jitter_sigma2=JITTER,
        sigma2=noise,
        magnSigma2=1.7,
        constSigma2=0.0,
        max_iter=0,
        report_level=0,
    )
    config = _atoms_configuration(RADII[0])
    model = gpr_optim.GaussianProcessRegression()
    model.initialize(parameters, config)
    model.set_hssvd_backend(hssvd)
    model.set_disable_output_normalization(True)
    model.set_hyperparameters(observation, config)
    model.set_magn_sigma2(1.7)
    model.set_length_scales([0.9])
    model.set_noise_sigma2(noise)
    # optimize() is the call that conditions the model on the observations,
    # and even with max_iter=0 its first call fits the signal variance, so the
    # reference takes every hyperparameter from the fitted model.
    model.optimize(observation)
    return model, observation


def _kernel(model) -> _DiatomicDerivativeRBF:
    (length,) = model.get_length_scales()
    return _DiatomicDerivativeRBF(model.get_magn_sigma2(), length)


def _tolerance(model) -> float:
    regularized = _kernel(model)(_augmented_inputs(RADII))
    regularized.flat[:: regularized.shape[0] + 1] += (
        model.get_noise_sigma2() + model.get_jitter()
    )
    return max(np.sqrt(np.finfo(float).eps), _forward_error_bound(regularized))


def _reference(model, observation):
    noise = model.get_noise_sigma2()
    targets = np.concatenate(
        [observation.E[:, 0]] + [observation.G[:, channel] for channel in range(6)]
    )
    reference = GaussianProcessRegressor(
        kernel=_kernel(model),
        alpha=noise + model.get_jitter(),
        optimizer=None,
        normalize_y=False,
    )
    reference.fit(_augmented_inputs(RADII), targets)
    mean, std = reference.predict(_augmented_inputs(QUERY_RADIUS), return_std=True)
    # GPRidge reports the variance of a noisy observation, and scikit-learn
    # reports the variance of the latent function.
    return mean, std**2 + noise


def _prediction(model):
    query = gpr_optim.Observation()
    query.R = _positions(QUERY_RADIUS)
    model.calculate_potential(query)
    mean = np.concatenate([query.E[:, 0], query.G[0]])
    model.calculate_variance(query)
    variance = np.concatenate([query.E[:, 0], query.G[0]])
    return mean, variance


def _assert_close(actual, expected, tolerance):
    # The bound is relative to the size of the whole vector, which also covers
    # the components that are zero.
    np.testing.assert_allclose(
        actual,
        expected,
        rtol=tolerance,
        atol=tolerance * np.max(np.abs(expected)),
    )


@pytest.mark.parametrize("noise", NOISE_LEVELS)
def test_dense_posterior_matches_sklearn(noise):
    model, observation = _fitted_model(hssvd=False, noise=noise)
    actual_mean, actual_variance = _prediction(model)
    expected_mean, expected_variance = _reference(model, observation)
    tolerance = _tolerance(model)
    _assert_close(actual_mean, expected_mean, tolerance)
    _assert_close(actual_variance, expected_variance, tolerance)


@pytest.mark.parametrize("noise", NOISE_LEVELS)
def test_hssvd_posterior_matches_dense(noise):
    dense, _ = _fitted_model(hssvd=False, noise=noise)
    hssvd, _ = _fitted_model(hssvd=True, noise=noise)
    tolerance = _tolerance(dense)
    np.testing.assert_allclose(
        hssvd.get_magn_sigma2(), dense.get_magn_sigma2(), rtol=tolerance
    )
    dense_mean, dense_variance = _prediction(dense)
    hssvd_mean, hssvd_variance = _prediction(hssvd)
    _assert_close(hssvd_mean, dense_mean, tolerance)
    _assert_close(hssvd_variance, dense_variance, tolerance)
