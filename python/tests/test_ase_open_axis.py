# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""A zero cell row is an open axis when an ASE cell is handed to the surrogate.

The cell is the ``gpr_dimer_config_t.cell`` convention
(``cellPeriodicAxes`` in ``MinImage.h``).
"""

from __future__ import annotations

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase import Atoms  # noqa: E402
from ase.calculators.emt import EMT  # noqa: E402

import gpridge.ase_active_gp as ase_active_gp  # noqa: E402
from gpridge._adapters import ase_potential  # noqa: E402
from gpridge.ase_active_gp import ActiveGPCalculator  # noqa: E402

# EMT values move in the last digits between ASE and NumPy releases, so
# these only bound the in-run reference that every adapter must match.
_BULK_CU2_ENERGY = 617.016106058893
_NONZERO_VACUUM_ENERGY = 5.522364097212724


def _skewed_slab():
    cell = np.array(
        [[10.0, 0.0, 0.0], [5.0, 5.0 * np.sqrt(3.0), 0.0], [0.0, 0.0, 20.0]]
    )
    positions = np.array([[0.0, 0.0, 1.0], [9.0, 0.2, 18.0]])
    return cell, positions


class _RecordingEngine:
    def __init__(self, oracle, **kwargs):
        self.oracle = oracle
        self.box = None

    def force(self, positions, atomic_numbers, box):
        self.box = None if box is None else np.array(box, dtype=float, copy=True)
        energy, forces = self.oracle(positions, atomic_numbers, box)
        return energy, forces, 0.0


def _through_calculator(monkeypatch, atoms):
    monkeypatch.setattr(ase_active_gp, "ActiveGPEngine", _RecordingEngine)
    atoms.calc = ActiveGPCalculator(EMT())
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    return energy, forces, atoms.calc._engine.box


def _emt(positions, cell, pbc):
    atoms = Atoms("Cu2", positions=positions, cell=cell, pbc=pbc)
    atoms.calc = EMT()
    return atoms.get_potential_energy(), atoms.get_forces()


def _ase_potential_on(positions, cell, pbc):
    atoms = Atoms("Cu2", positions=positions, cell=cell, pbc=pbc)
    atoms.calc = EMT()
    forces = np.zeros((2, 3))
    energy = ase_potential(atoms)(positions, np.array([29, 29]), forces, cell)
    return atoms, energy, forces


def test_nonzero_vacuum_row_stays_and_both_adapters_agree(monkeypatch):
    cell, positions = _skewed_slab()
    atoms = Atoms("Cu2", positions=positions, cell=cell, pbc=[True, True, False])
    energy, forces, box = _through_calculator(monkeypatch, atoms)
    expected_box = cell.copy()
    expected_box[2] = 0.0
    _open_atoms, open_wrapped, open_wrapped_forces = _ase_potential_on(
        positions, expected_box, [True, True, False]
    )
    _direct, wrapped, wrapped_forces = _ase_potential_on(
        positions, cell, [True, True, False]
    )
    open_energy, open_forces = _emt(positions, cell, [True, True, False])
    periodic_energy, periodic_forces = _emt(positions, cell, True)

    assert open_energy == pytest.approx(7.02, rel=1e-9)
    assert energy == open_energy
    assert open_wrapped == open_energy
    np.testing.assert_array_equal(forces, open_forces)
    np.testing.assert_array_equal(open_wrapped_forces, open_forces)
    np.testing.assert_array_equal(box, expected_box)
    np.testing.assert_array_equal(atoms.cell.array, cell)
    assert _open_atoms.pbc.tolist() == [True, True, False]
    assert periodic_energy == pytest.approx(_NONZERO_VACUUM_ENERGY, rel=1e-9)
    assert wrapped == periodic_energy
    np.testing.assert_array_equal(wrapped_forces, periodic_forces)
    assert _direct.pbc.tolist() == [True, True, True]


def test_fully_periodic_cell_is_unchanged(monkeypatch):
    cell = np.eye(3) * 10.0
    positions = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    atoms = Atoms("Cu2", positions=positions, cell=cell, pbc=True)
    energy, forces, box = _through_calculator(monkeypatch, atoms)
    reference_energy, reference_forces = _emt(positions, cell, True)

    assert energy == pytest.approx(reference_energy, rel=0.0, abs=0.0)
    np.testing.assert_allclose(forces, reference_forces, rtol=0.0, atol=0.0)
    np.testing.assert_array_equal(box, cell)


def test_bulk_cu2_energy_stays_bit_identical(monkeypatch):
    cell = np.eye(3) * 3.6
    positions = np.array([[0.1, 1.8, 1.8], [3.4, 1.8, 1.8]])
    atoms = Atoms("Cu2", positions=positions, cell=cell, pbc=True)
    energy, forces, box = _through_calculator(monkeypatch, atoms)
    reference_energy, reference_forces = _emt(positions, cell, True)

    assert reference_energy == pytest.approx(_BULK_CU2_ENERGY, rel=1e-9)
    assert energy == reference_energy
    np.testing.assert_array_equal(forces, reference_forces)
    np.testing.assert_array_equal(box, cell)

    direct = Atoms("Cu2", positions=positions, cell=cell, pbc=True)
    direct.calc = EMT()
    forces_out = np.zeros((2, 3))
    wrapped = ase_potential(direct)(positions, np.array([29, 29]), forces_out, cell)
    assert wrapped == reference_energy
    assert direct.pbc.tolist() == [True, True, True]
    np.testing.assert_array_equal(forces_out, reference_forces)


def test_nonperiodic_results_stay_the_same(monkeypatch):
    positions = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    isolated = Atoms("Cu2", positions=positions, pbc=False)
    energy, forces, box = _through_calculator(monkeypatch, isolated)
    reference_energy, reference_forces = _emt(positions, None, False)
    assert box is None
    assert energy == pytest.approx(reference_energy, rel=0.0, abs=0.0)
    np.testing.assert_allclose(forces, reference_forces, rtol=0.0, atol=0.0)

    # Flags that are all false keep the system open even when a container cell
    # is stored on the Atoms object.
    cell = np.eye(3) * 10.0
    stored = Atoms("Cu2", positions=positions, cell=cell, pbc=False)
    stored_energy, stored_forces, stored_box = _through_calculator(monkeypatch, stored)
    assert stored_box is None
    np.testing.assert_array_equal(stored.cell.array, cell)
    assert stored_energy == pytest.approx(reference_energy, rel=0.0, abs=0.0)
    np.testing.assert_allclose(stored_forces, reference_forces, rtol=0.0, atol=0.0)


def test_ase_potential_leaves_a_zero_row_open(monkeypatch):
    cell, positions = _skewed_slab()
    cell = cell.copy()
    cell[2] = 0.0
    atoms, energy, forces = _ase_potential_on(positions, cell, [True, True, True])
    calc_atoms = Atoms("Cu2", positions=positions, cell=cell, pbc=[True, True, True])
    calc_energy, calc_forces, box = _through_calculator(monkeypatch, calc_atoms)
    reference_energy, reference_forces = _emt(positions, cell, [True, True, False])

    assert atoms.pbc.tolist() == [True, True, False]
    assert reference_energy == pytest.approx(7.02, rel=1e-9)
    assert energy == reference_energy
    assert calc_energy == reference_energy
    np.testing.assert_array_equal(forces, reference_forces)
    np.testing.assert_array_equal(calc_forces, reference_forces)
    assert np.isfinite(forces).all()
    assert np.isfinite(calc_forces).all()
    np.testing.assert_array_equal(box, cell)
    np.testing.assert_array_equal(calc_atoms.cell.array, cell)


def test_ase_potential_full_and_empty_boxes_stay_put():
    cell = np.eye(3) * 10.0
    positions = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    periodic = Atoms("Cu2", positions=positions, cell=cell, pbc=True)
    periodic.calc = EMT()
    forces = np.zeros((2, 3))
    energy = ase_potential(periodic)(positions, np.array([29, 29]), forces, cell)
    reference_energy, reference_forces = _emt(positions, cell, True)
    assert periodic.pbc.tolist() == [True, True, True]
    assert energy == pytest.approx(reference_energy, rel=0.0, abs=0.0)
    np.testing.assert_allclose(forces, reference_forces, rtol=0.0, atol=0.0)

    isolated = Atoms("Cu2", positions=positions, pbc=False)
    isolated.calc = EMT()
    forces = np.zeros((2, 3))
    ase_potential(isolated)(positions, np.array([29, 29]), forces, np.zeros((3, 3)))
    assert isolated.pbc.tolist() == [False, False, False]
    assert ase is not None


def test_open_first_row_is_read_by_row(monkeypatch):
    # Read by column this cell has no zero; a sign test drops the c row.
    cell = np.array([[0.0, 0.0, 0.0], [5.0, 8.0, 0.0], [0.0, 0.0, -12.0]])
    positions = np.array([[0.0, 0.0, 1.0], [1.0, 1.0, -9.5]])
    reference_energy, reference_forces = _emt(positions, cell, [False, True, True])
    open_c_energy, _ = _emt(positions, cell, [False, True, False])
    assert reference_energy != open_c_energy

    atoms = Atoms("Cu2", positions=positions, cell=np.eye(3) * 30.0, pbc=True)
    atoms.calc = EMT()
    forces = np.zeros((2, 3))
    energy = ase_potential(atoms)(positions, np.array([29, 29]), forces, cell)
    assert atoms.pbc.tolist() == [False, True, True]
    np.testing.assert_array_equal(atoms.cell.array, cell)
    assert energy == reference_energy
    np.testing.assert_array_equal(forces, reference_forces)

    calc_atoms = Atoms("Cu2", positions=positions, cell=cell, pbc=True)
    calc_energy, calc_forces, box = _through_calculator(monkeypatch, calc_atoms)
    np.testing.assert_array_equal(box, cell)
    assert calc_energy == reference_energy
    np.testing.assert_array_equal(calc_forces, reference_forces)


def test_ase_potential_zero_box_leaves_the_caller_cell():
    cell = np.eye(3) * 3.6
    positions = np.array([[0.1, 1.8, 1.8], [3.4, 1.8, 1.8]])
    atoms = Atoms("Cu2", positions=positions, cell=cell, pbc=True)
    atoms.calc = EMT()
    forces = np.zeros((2, 3))
    energy = ase_potential(atoms)(
        positions, np.array([29, 29]), forces, np.zeros((3, 3))
    )
    reference_energy, reference_forces = _emt(positions, cell, True)
    assert atoms.pbc.tolist() == [True, True, True]
    np.testing.assert_array_equal(atoms.cell.array, cell)
    assert energy == reference_energy
    np.testing.assert_array_equal(forces, reference_forces)
