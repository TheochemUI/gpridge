"""Exterior Matsubara pair sums of the Hill tail against the closed-form full sum."""

import math

import numpy as np
import pytest

from gpridge.instanton.circle_hess import PathHessianGP, posterior_mean
from gpridge.instanton.spectral import hill

BETA = 3157.75
OMEGA = np.array([2.0e-6, 3.0e-5, 4.0e-4])
J_CUT = 4000
# The large-j expansion beyond J_CUT is cut after 1/J^7.
RTOL = 1e-10


def _closed(n, mag2):
    fac = (BETA / (2.0 * math.pi)) ** 2
    root = np.sqrt(fac * OMEGA)
    return sum(
        mag2[a, b] * fac**2 * hill._matsubara_pair(n, root[a], root[b])
        for a in range(OMEGA.size)
        for b in range(OMEGA.size)
    )


def _mag2():
    return np.random.default_rng(0).random((OMEGA.size, OMEGA.size))


@pytest.mark.parametrize(
    "n, modes", [(12, 1), (12, 4), (40, 2), (40, 19), (-40, 4), (-40, 19)]
)
def test_full_sum_without_interior_pair(n, modes):
    assert abs(n) > 2 * modes + 1
    mag2 = _mag2()
    got = hill._full_pair_dot(n, OMEGA, mag2, BETA, modes, J_CUT)
    assert got == pytest.approx(_closed(n, mag2), rel=RTOL)


@pytest.mark.parametrize("n", [5, 12, 40])
def test_full_sum_does_not_depend_on_section(n):
    mag2 = _mag2()
    sums = [
        hill._full_pair_dot(n, OMEGA, mag2, BETA, modes, J_CUT)
        for modes in (1, 2, 4, 8, 19, 20, 64)
    ]
    assert sums == pytest.approx([sums[-1]] * len(sums), rel=RTOL)


@pytest.mark.parametrize("n", [12, 40, -40])
@pytest.mark.parametrize("modes", [1, 4, 19, 64])
def test_direct_exterior_and_interior_make_the_full_sum(n, modes):
    fac = (BETA / (2.0 * math.pi)) ** 2
    oa, ob = OMEGA[0], OMEGA[2]
    full, _ = hill._pair_sums(n, oa, ob, fac * oa, fac * ob, BETA, modes, J_CUT)
    ref = fac**2 * hill._matsubara_pair(n, math.sqrt(fac * oa), math.sqrt(fac * ob))
    assert full == pytest.approx(ref, rel=RTOL)


def test_band_limited_hessian_interpolates_the_highest_cosine_mode():
    constant = np.diag([4.0, 2.0])
    highest = np.array([[0.3, -0.1], [-0.1, 0.2]])

    def hessian(theta):
        return constant + np.cos(4.0 * theta)[:, None, None] * highest

    nodes = np.linspace(0.0, np.pi, 5)
    query = np.r_[nodes, np.pi / 7, -np.pi / 7]
    predicted, tail = posterior_mean(BETA, query, hessian(nodes))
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
