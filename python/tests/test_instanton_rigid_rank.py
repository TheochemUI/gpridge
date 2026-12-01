"""Rank of the rigid-mode bases of the spectral instanton for linear and bent molecules."""

import numpy as np
import pytest

from gpridge.instanton.spectral.cc_galerkin import numerical_rank, rigid_generators_cc
from gpridge.instanton.spectral.spectral import _eckart_basis, rigid_generators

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


@pytest.mark.parametrize("generate", [rigid_generators, rigid_generators_cc])
def test_linear_orbit_keeps_both_nonzero_rotations(generate):
    linear_x = LINEAR[:, [2, 0, 1]]
    path_modes = np.stack([linear_x, 0.1 * linear_x])
    coeff = path_modes.reshape(2, -1)
    q = generate(coeff, 3157.75, MASSES, 16)

    assert q.shape == (coeff.size, 5)
    for axis in ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]):
        rotation = np.cross(axis, path_modes).reshape(-1)
        np.testing.assert_allclose(q @ (q.T @ rotation), rotation, atol=1e-14, rtol=0)
