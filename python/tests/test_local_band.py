# SPDX-License-Identifier: MIT
"""The periodic local band through the Python bindings.

The system is the first Pt(111) heptamer pair of the periodic example: 343
atoms, 168 of them fixed, an orthorhombic cell, a Morse pair potential.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import gpr_optim._core as core  # noqa: F401

ase = pytest.importorskip("ase")
from ase.calculators.morse import MorsePotential  # noqa: E402

readcon = pytest.importorskip("readcon")

from gpr_optim import ConvergenceNorm, GPLocalBand, GPNEBConfig, NEBMode  # noqa: E402

INPUTS = (
    Path(__file__).resolve().parents[2]
    / "paper"
    / "jcim"
    / "records"
    / "periodic"
    / "inputs"
    / "heptamer"
)
# Morse parameters of the benchmark: depth (eV), range (1/A), minimum (A).
DEPTH, RANGE, MINIMUM = 0.7102, 1.6047, 2.897
CUTOFF = 9.5


def morse():
    # ASE takes the range as rho0 = a * r0 and the two cutoff radii in units
    # of r0; the potential switches off smoothly between them.
    return MorsePotential(
        epsilon=DEPTH,
        rho0=RANGE * MINIMUM,
        r0=MINIMUM,
        rcut1=(CUTOFF - 0.5) / MINIMUM,
        rcut2=CUTOFF / MINIMUM,
    )


def endpoints():
    reactant = readcon.read_first_frame(str(INPUTS / "reactant.con")).to_ase()
    product = readcon.read_first_frame(str(INPUTS / "product.con")).to_ase()
    return reactant, product


def test_local_mode_and_its_fields_are_bound():
    assert int(NEBMode.GP_LOCAL) == 5
    cfg = GPNEBConfig()
    assert cfg.gp_local_window == 16
    assert cfg.gp_local_phase is True
    cfg.gp_local_pair_cutoff = 6.0
    assert cfg.gp_local_pair_cutoff == 6.0
    assert cfg.convergence_force_norm is None
    cfg.convergence_force_norm = ConvergenceNorm.L2
    assert cfg.convergence_force_norm == ConvergenceNorm.L2
    cfg.cell = [10.0, 0.0, 0.0, 0.0, 11.0, 0.0, 0.0, 0.0, 12.0]
    assert list(cfg.cell)[4] == 11.0
    cfg.moving_atoms = [True, False, True]
    assert list(cfg.moving_atoms) == [True, False, True]
    cfg.frozen_positions = np.arange(6.0)
    assert np.array_equal(cfg.frozen_positions, np.arange(6.0))
    cfg.atomic_numbers = [78, 78, 78]
    cfg.frozen_atomic_numbers = [78, 78]
    assert list(cfg.frozen_atomic_numbers) == [78, 78]


def test_band_holds_the_moving_atoms_and_pins_the_fixed_ones():
    reactant, product = endpoints()
    band = GPLocalBand(reactant, product, morse())
    assert band.periodic
    cfg = band.config(fmax=0.01, steps=10, norm="l2")
    assert cfg.mode == NEBMode.GP_LOCAL
    assert cfg.n_atoms == 175
    assert len(cfg.frozen_atomic_numbers) == 168
    assert cfg.frozen_positions.size == 3 * 168
    assert list(cfg.cell)[0] == pytest.approx(reactant.cell.array[0, 0])
    assert cfg.convergence_force_norm == ConvergenceNorm.L2


def test_local_band_reaches_the_saddle_of_the_true_force_band():
    reactant, product = endpoints()

    local = GPLocalBand.from_con(
        INPUTS / "reactant.con", INPUTS / "product.con", morse(), n_images=8
    )
    assert local.periodic
    assert local.run(fmax=0.01, steps=400, norm="l2")
    assert len(local.images) == 10
    # The fixed atoms of every image sit where the reactant has them.
    fixed = [i for i in range(len(reactant)) if i in set(reactant.constraints[0].index)]
    for image in local.images:
        assert np.array_equal(
            image.get_positions()[fixed], reactant.get_positions()[fixed]
        )

    standard = GPLocalBand(
        reactant, product, morse(), n_images=8, mode=NEBMode.Standard
    )
    assert standard.run(fmax=0.01, steps=2000, norm="l2")

    assert local.barrier == pytest.approx(standard.barrier, abs=1e-3)
    # The surrogate band measures one image per round; the true-force band
    # measures every image at every step.
    assert local.oracle_calls < standard.oracle_calls
