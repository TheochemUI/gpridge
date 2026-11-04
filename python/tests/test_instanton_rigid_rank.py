"""Rank of the rigid-mode bases of the spectral instanton for linear and bent molecules."""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [
    os.path.join(HERE, ".."),
    os.path.join(HERE, "..", "gpr_optim", "instanton", "spectral"),
]

from gpr_optim.instanton.spectral.cc_galerkin import numerical_rank, rigid_generators_cc  # noqa: E402
from gpr_optim.instanton.spectral.spectral import _eckart_basis  # noqa: E402

MASSES = np.repeat([15.999, 12.011, 15.999], 3)
LINEAR = np.array([[0.0, 0.0, -2.2], [0.0, 0.0, 0.0], [0.0, 0.0, 2.2]])
BENT = np.array([[0.0, 0.6, -2.2], [0.0, 0.0, 0.0], [0.0, 0.6, 2.2]])


def test_empty_factor_has_rank_zero():
    assert numerical_rank(np.zeros((0, 0)), (0, 0)) == 0


@pytest.mark.parametrize("x, rank", [(LINEAR, 5), (BENT, 6)])
def test_eckart_basis(x, rank):
    q, _, _ = _eckart_basis(x.reshape(-1), MASSES)
    assert q.shape == (9, rank)
    np.testing.assert_allclose(q.T @ q, np.eye(rank), atol=1e-14)


@pytest.mark.parametrize("x, rank", [(LINEAR, 5), (BENT, 6)])
def test_rigid_generators_on_an_orbit(x, rank):
    coeff = np.zeros((9, 9))
    coeff[0] = x.reshape(-1)
    stretch = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    coeff[1] = 0.1 * stretch.reshape(-1)
    coeff[2] = 0.02 * stretch.reshape(-1)
    q = rigid_generators_cc(coeff, 3157.75, MASSES)
    assert q.shape == (coeff.size, rank)
    np.testing.assert_allclose(q.T @ q, np.eye(rank), atol=1e-14)
