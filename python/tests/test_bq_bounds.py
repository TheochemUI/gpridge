"""Explicit integration bounds for Bayesian quadrature."""

import math
import struct

import numpy as np
import pytest

import gpr_optim
from gpr_optim import errors


def _bits(value):
    return struct.pack("<d", float(value))


def _polynomial(x):
    return 6.0 * x * (1.0 - x) * (0.5 - x) + 1.5 * x * (1.0 - x)


def _model():
    config = gpr_optim.BQConfig()
    config.dimension = 1
    config.kernel = gpr_optim.BQKernel.SE
    config.hyper_mode = gpr_optim.BQHyperMode.Marginalized
    return gpr_optim.BayesianQuadrature(config)


def test_endpoint_box_matches_the_inferred_training_path():
    x = np.array([[0.0], [0.25], [0.5], [0.75], [1.0]])
    y = _polynomial(x[:, 0])
    noise = np.zeros(5)
    inferred = _model()
    inferred.train(x, y, noise)
    bounded = _model()
    bounded.train_bounded(x, y, noise, np.array([0.0]), np.array([1.0]))
    left = inferred.integrate(np.array([0.0]), np.array([1.0]))
    right = bounded.integrate(np.array([0.0]), np.array([1.0]))
    assert _bits(left[0]) == _bits(right[0])
    assert _bits(left[1]) == _bits(right[1])


def test_missing_endpoints_move_the_integral_and_cover_the_truth():
    x = np.array([[0.12], [0.31], [0.48], [0.67], [0.86]])
    y = _polynomial(x[:, 0])
    noise = np.zeros(5)
    lower = np.array([0.0])
    upper = np.array([1.0])
    inferred = _model()
    inferred.train(x, y, noise)
    bounded = _model()
    bounded.train_bounded(x, y, noise, lower, upper)
    inferred_mean, _inferred_variance = inferred.integrate(lower, upper)
    mean, variance = bounded.integrate(lower, upper)
    # Central 95% normal quantile, erfc(z / sqrt(2)) / 2 = 0.025.
    lower_z, upper_z = 0.0, 4.0
    for _ in range(60):
        mid = 0.5 * (lower_z + upper_z)
        tail = 0.5 * math.erfc(mid / math.sqrt(2.0))
        if tail > 0.025:
            lower_z = mid
        else:
            upper_z = mid
    z = 0.5 * (lower_z + upper_z)
    assert abs(float(mean) - 0.25) <= z * float(variance) ** 0.5
    scale = max(1.0, abs(float(mean)), abs(float(inferred_mean)))
    assert abs(float(mean) - float(inferred_mean)) > 128.0 * np.finfo(float).eps * scale


def test_a_point_outside_the_box_is_rejected():
    x = np.array([[0.2], [0.5], [0.8]])
    y = _polynomial(x[:, 0])
    noise = np.zeros(3)
    model = _model()
    model.train(x, y, noise)
    with pytest.raises(errors.InvalidArgumentError):
        model.train_bounded(x, y, noise, np.array([0.3]), np.array([1.0]))
    assert model.n_observations == 3
