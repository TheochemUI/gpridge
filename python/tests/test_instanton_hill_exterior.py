"""Exterior Matsubara pair sums of the Hill tail against the closed-form full sum."""

import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [
    os.path.join(HERE, ".."),
    os.path.join(HERE, "..", "gpr_optim", "instanton", "spectral"),
]

from gpr_optim.instanton.spectral import hill  # noqa: E402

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
