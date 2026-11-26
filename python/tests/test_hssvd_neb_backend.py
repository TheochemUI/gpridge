# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""neb_search_gp_potential must train with GPNEBConfig.use_hssvd_solver."""

import numpy as np

import gpr_optim
from gpr_optim import GPNEBConfig, NEBMode, neb_search_gp_potential


def _harmonic(positions, atomic_numbers, cell):
    del atomic_numbers, cell
    pos = np.asarray(positions, dtype=np.float64).reshape(-1)
    delta = np.array(
        [pos[3] - pos[0], pos[4] - pos[1], pos[5] - pos[2]], dtype=np.float64
    )
    dist = float(np.linalg.norm(delta))
    stretch = dist - 1.0
    energy = 0.5 * stretch * stretch
    grad = np.zeros(6, dtype=np.float64)
    scale = stretch / dist if dist > 1e-12 else 0.0
    grad[0:3] = -scale * delta
    grad[3:6] = scale * delta
    return float(energy), (-grad).reshape(-1, 3), 0.0, 0.0


def _search(use_hssvd_solver):
    pot = gpr_optim.from_rgpot(_harmonic)
    r0 = np.array([0.0, 0.0, 0.0, 1.40, 0.0, 0.0])
    r1 = np.array([0.0, 0.0, 0.0, 0.90, 0.0, 0.0])
    atoms = gpr_optim.AtomsConfiguration()
    atoms.positions = r0.reshape(1, 6)
    atoms.is_frozen = np.zeros((1, 2), dtype=np.uint8)
    atoms.id = np.array([[0, 1]], dtype=np.uint32)
    atoms.atomic_nrs = np.array([[1, 1]], dtype=np.int32)
    gpr_optim.initialize_atoms_config(
        atoms,
        np.array([0, 0], dtype=np.uint32),
        np.array([[1.40, 0.0, 0.0]]),
        -1.0,
        1,
    )
    config = GPNEBConfig()
    config.mode = NEBMode.GP_OIE
    config.max_outer_iter = 2
    config.max_inner_iter = 2
    config.use_idpp = False
    config.verbose = False
    config.use_hssvd_solver = use_hssvd_solver
    return neb_search_gp_potential(
        pot,
        atoms,
        r0,
        r1,
        1,
        config,
        gp_params={
            "sigma2": 1e-4,
            "jitter_sigma2": 1e-4,
            "magnSigma2": 1.0,
            "max_iter": 1,
        },
    )


def test_neb_search_gp_potential_forwards_the_solver():
    on = _search(True)
    off = _search(False)
    assert on.hssvd_factorizations > 0
    assert off.hssvd_factorizations == 0
    assert off.cholesky_factorizations > 0
