# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The surrogate trained on Hessians through the C ABI."""

import numpy as np
import pytest

import gpridge
from gpridge import HessianSurrogate
from gpridge.errors import InvalidArgumentError, NotTrainedError


def morse(x):
    """Energy, gradient and Hessian of a sum of Morse pairs."""
    r = x.reshape(-1, 3)
    n = len(r)
    energy, gradient, hessian = 0.0, np.zeros((n, 3)), np.zeros((n, 3, n, 3))
    for a in range(n):
        for b in range(a + 1, n):
            d = r[a] - r[b]
            length = np.linalg.norm(d)
            u = np.exp(-(length - 1.4))
            slope, curvature = 0.2 * (u - u * u), 0.2 * (2 * u * u - u)
            energy += 0.1 * (u * u - 2 * u)
            block = (curvature - slope / length) * np.outer(d, d) / length**2
            block += np.eye(3) * slope / length
            gradient[a] += slope * d / length
            gradient[b] -= slope * d / length
            for i, j, sign in ((a, a, 1), (b, b, 1), (a, b, -1), (b, a, -1)):
                hessian[i, :, j, :] += sign * block
    return energy, gradient.ravel(), hessian.reshape(3 * n, 3 * n)


def bent(t):
    return np.array([0, 0, 0, 1.5 + 0.2 * t, 0, 0, -0.3, 1.4 - 0.1 * t, 0.1])


def rows(ts):
    x = np.array([bent(t) for t in ts])
    e, g, h = (np.array(v) for v in zip(*(morse(p) for p in x)))
    return x, e, g, h


def test_name_is_exported():
    assert "HessianSurrogate" in gpridge.__all__


def test_observes_fits_and_predicts():
    model = HessianSurrogate([8, 1, 1])
    assert model.n_coords == 9
    assert model.n_observations == 0
    with pytest.raises(NotTrainedError):
        model.fit()
    x, e, g, h = rows([-1.0, 1.0])
    model.observe(x, e, g, h)
    extra = rows([0.2])
    model.observe(*extra[:3])
    assert model.n_observations == 3
    assert np.isfinite(model.fit())
    scales, signal = model.hyperparameters()
    assert scales.shape == (2,)
    assert (scales > 0).all() and signal > 0

    energy, gradient, hessian, deviation = model.predict(x)
    np.testing.assert_allclose(energy, e, atol=1e-6)
    np.testing.assert_allclose(gradient, g, atol=1e-7)
    assert hessian.shape == (2, 9, 9)
    np.testing.assert_allclose(hessian, h, atol=1e-6)
    query = rows([0.5])
    energy, _, hessian, _ = model.predict(query[0])
    assert abs(energy[0] - query[1][0]) < 1e-3
    np.testing.assert_allclose(hessian, query[3], atol=2e-2)
    # Far outside the data the deviation is no longer lost in rounding.
    far = model.predict(rows([6.0])[0])[3]
    assert far[0] > 10 * deviation[0]
    assert far[0] > 0
    assert model.predict(query[0], hessian=False)[2] is None


def test_noise_loosens_the_fit():
    x, e, g, h = rows([-1.0, 0.0, 1.0])
    model = HessianSurrogate([8, 1, 1])
    model.observe(x, e, g, h, 1e-3, 1e-3, 1e-2)
    model.fit(optimize=True)
    deviation = model.predict(x)[3]
    assert (deviation > 1e-5).all()
    assert (deviation < 1e-3).all()


def test_rejects_bad_input():
    with pytest.raises(InvalidArgumentError):
        HessianSurrogate([1])
    model = HessianSurrogate([8, 1, 1])
    x, e, g, h = rows([0.0])
    with pytest.raises(InvalidArgumentError):
        model.observe(x[:, :6], e, g[:, :6])
    with pytest.raises(InvalidArgumentError):
        model.observe(x, e, g, h[:, :8, :])
    with pytest.raises(InvalidArgumentError):
        model.observe(x, e, g, noise_energy=-1.0)
    assert model.n_observations == 0
    with pytest.raises(NotTrainedError):
        model.predict(x)
