# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Interpolation and angle symmetry of instanton Hessian surrogates."""

import numpy as np
import pytest

from gpridge.instanton.circle_hess import PathHessianGP, posterior_mean


def test_band_limited_hessian_interpolates_the_highest_cosine_mode():
    constant = np.diag([4.0, 2.0])
    highest = np.array([[0.3, -0.1], [-0.1, 0.2]])

    def hessian(theta):
        return constant + np.cos(4.0 * theta)[:, None, None] * highest

    nodes = np.linspace(0.0, np.pi, 5)
    query = np.r_[nodes, np.pi / 7, -np.pi / 7]
    predicted, tail = posterior_mean(3157.75, query, hessian(nodes))
    np.testing.assert_allclose(predicted, hessian(query), atol=1e-13, rtol=0)
    assert tail == pytest.approx(0.3)


def test_path_hessian_posterior_shares_data_across_equivalent_angles():
    theta = np.array([0.0, np.pi / 3, 2 * np.pi / 3, np.pi])
    hessians = np.array([np.diag([4.0 + np.cos(angle), 2.0]) for angle in theta])
    model = PathHessianGP()
    assert model.add(theta, hessians) == len(theta)
    assert model.add(-theta, hessians) == 0

    mean, std = model.predict(theta)
    reflected_mean, reflected_std = model.predict(2 * np.pi - theta)
    np.testing.assert_allclose(mean, hessians, atol=1e-8, rtol=0)
    np.testing.assert_allclose(reflected_mean, mean, atol=1e-13, rtol=0)
    np.testing.assert_allclose(reflected_std, std, atol=1e-13, rtol=0)
