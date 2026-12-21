# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The pyeonclient Matter overlay, against duck-typed Matter stand-ins."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

pytest.importorskip("ase")

from ase import Atoms
from ase.calculators.emt import EMT

from gpridge import pyeon_bridge as pb


class FakeMatter:
    """Matter surface: positions property, atomic_numbers, optional cell."""

    def __init__(self, positions, numbers=None, cell=None, masses=None):
        self.positions = np.asarray(positions, dtype=float)
        self.atomic_numbers = (
            np.full(len(self.positions), 29) if numbers is None else numbers
        )
        if cell is not None:
            self.cell = cell
        if masses is not None:
            self.masses = masses
        self.potential_energy = 0.0
        self.forces = np.zeros_like(self.positions)


@pytest.fixture
def no_pyeonclient(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyeonclient", None)


@pytest.fixture
def fake_pyeonclient(monkeypatch):
    """A pyeonclient whose ASE bridge records its calls."""
    calls = {}
    package = types.ModuleType("pyeonclient")
    bridge = types.ModuleType("pyeonclient.ase_bridge")

    def matter_to_ase(matter, pbc=None):
        calls["m2a"] = (matter, pbc)
        return Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])

    def ase_to_matter(atoms, potential=None, parameters=None):
        calls["a2m"] = (atoms, potential, parameters)
        return "matter"

    bridge.matter_to_ase = matter_to_ase
    bridge.ase_to_matter = ase_to_matter
    package.ase_bridge = bridge
    monkeypatch.setitem(sys.modules, "pyeonclient", package)
    monkeypatch.setitem(sys.modules, "pyeonclient.ase_bridge", bridge)
    return calls


def test_pyeonclient_availability_follows_the_import(no_pyeonclient, monkeypatch):
    assert pb.pyeonclient_available() is False
    monkeypatch.setitem(sys.modules, "pyeonclient", types.ModuleType("pyeonclient"))
    assert pb.pyeonclient_available() is True


def test_positions_accept_atoms_flat_arrays_and_matter():
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    np.testing.assert_allclose(pb.matter_positions_flat(atoms), [0, 0, 0, 1, 0, 0])
    flat = types.SimpleNamespace(positions=np.arange(6.0))
    np.testing.assert_allclose(pb.matter_positions_flat(flat), np.arange(6.0))
    matter = FakeMatter([[0, 0, 0], [1, 1, 1]])
    assert pb.matter_positions_flat(matter).shape == (6,)
    getter = types.SimpleNamespace(
        positions=None, get_positions=lambda: np.ones((2, 3))
    )
    assert pb.matter_positions_flat(getter).shape == (6,)


@pytest.mark.parametrize(
    "bad, error",
    [
        (types.SimpleNamespace(), TypeError),
        (types.SimpleNamespace(positions=np.arange(5.0)), ValueError),
        (types.SimpleNamespace(positions=np.zeros((2, 2))), ValueError),
    ],
)
def test_positions_reject_what_is_not_n_by_three(bad, error):
    with pytest.raises(error):
        pb.matter_positions_flat(bad)


def test_atomic_numbers_come_from_matter_or_atoms_and_must_exist():
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    np.testing.assert_array_equal(pb._atomic_numbers(atoms), [1, 1])
    matter = FakeMatter([[0, 0, 0]], numbers=[29])
    np.testing.assert_array_equal(pb._atomic_numbers(matter), [29])
    with pytest.raises(TypeError, match="atomic_numbers"):
        pb._atomic_numbers(types.SimpleNamespace(positions=np.zeros((1, 3))))


def test_matter_to_ase_builds_atoms_with_cell_and_masses(no_pyeonclient):
    matter = FakeMatter(
        [[0, 0, 0], [2.5, 0, 0]],
        cell=np.eye(3).reshape(-1) * 10.0,
        masses=[63.5, 63.5],
    )
    atoms = pb.matter_to_ase(matter, calculator=EMT())
    assert atoms.get_chemical_symbols() == ["Cu", "Cu"]
    np.testing.assert_allclose(atoms.cell.array, np.eye(3) * 10.0)
    assert atoms.pbc.all()
    np.testing.assert_allclose(atoms.get_masses(), [63.5, 63.5])
    assert atoms.calc is not None
    explicit = pb.matter_to_ase(matter, pbc=False)
    assert not explicit.pbc.any()


def test_matter_to_ase_without_a_cell_is_open_unless_pbc_is_given(no_pyeonclient):
    matter = FakeMatter([[0, 0, 0], [2.5, 0, 0]])
    assert not pb.matter_to_ase(matter).pbc.any()
    assert pb.matter_to_ase(matter, pbc=True).pbc.all()


def test_matter_to_ase_rejects_a_species_count_mismatch(no_pyeonclient):
    matter = FakeMatter([[0, 0, 0], [2.5, 0, 0]], numbers=[29])
    with pytest.raises(ValueError, match="atomic_numbers length"):
        pb.matter_to_ase(matter)


def test_matter_to_ase_prefers_the_pyeonclient_converter(fake_pyeonclient):
    matter = FakeMatter([[0, 0, 0], [2.5, 0, 0]])
    calc = EMT()
    atoms = pb.matter_to_ase(matter, calculator=calc, pbc=False)
    assert fake_pyeonclient["m2a"] == (matter, False)
    assert atoms.calc is calc
    assert pb.matter_to_ase(matter).calc is None


def test_matter_to_ase_falls_back_when_the_converter_raises(monkeypatch):
    package = types.ModuleType("pyeonclient")
    bridge = types.ModuleType("pyeonclient.ase_bridge")

    def incompatible(matter, pbc=None):
        raise TypeError("incompatible converter signature")

    bridge.matter_to_ase = incompatible
    package.ase_bridge = bridge
    monkeypatch.setitem(sys.modules, "pyeonclient", package)
    monkeypatch.setitem(sys.modules, "pyeonclient.ase_bridge", bridge)
    atoms = pb.matter_to_ase(FakeMatter([[0, 0, 0], [2.5, 0, 0]]))
    assert len(atoms) == 2

    def broken(matter, pbc=None):
        raise RuntimeError("converter failed")

    bridge.matter_to_ase = broken
    with pytest.raises(RuntimeError, match="converter failed"):
        pb.matter_to_ase(FakeMatter([[0, 0, 0], [2.5, 0, 0]]))


def test_ase_to_matter_needs_pyeonclient(no_pyeonclient):
    with pytest.raises(ImportError, match="pyeonclient"):
        pb.ase_to_matter(Atoms("H"))


def test_ase_to_matter_forwards_to_the_pyeonclient_bridge(fake_pyeonclient):
    atoms = Atoms("H")
    assert pb.ase_to_matter(atoms, potential="p", parameters="q") == "matter"
    assert fake_pyeonclient["a2m"] == (atoms, "p", "q")


def test_path_matrix_stacks_frames_and_checks_their_sizes():
    frames = [
        Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]]),
        FakeMatter([[0, 0, 0], [2, 0, 0]], numbers=[1, 1]),
    ]
    matrix = pb.path_matrix_from_matters(frames)
    assert matrix.shape == (2, 6)
    with pytest.raises(ValueError, match=">= 2 frames"):
        pb.path_matrix_from_matters(frames[:1])
    with pytest.raises(ValueError, match="frame 1 coord size"):
        pb.path_matrix_from_matters(
            [frames[0], Atoms("H3", positions=np.zeros((3, 3)))]
        )


def test_apply_path_matrix_writes_matter_and_atoms_in_place():
    matter = FakeMatter([[0, 0, 0], [1, 0, 0]])
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    path = np.array([[0, 0, 0, 2, 0, 0], [0, 0, 0, 3, 0, 0]], dtype=float)
    pb.apply_path_matrix_to_matters([matter, atoms], path)
    np.testing.assert_allclose(matter.positions[1], [2, 0, 0])
    np.testing.assert_allclose(atoms.get_positions()[1], [3, 0, 0])


def test_apply_path_matrix_rejects_bad_shapes_and_unwritable_frames():
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    with pytest.raises(ValueError, match="path rows"):
        pb.apply_path_matrix_to_matters([atoms], np.zeros((2, 6)))
    with pytest.raises(TypeError, match="no positions"):
        pb.apply_path_matrix_to_matters([types.SimpleNamespace()], np.zeros((1, 6)))
    readonly = types.SimpleNamespace(get_positions=lambda: np.zeros((2, 3)))
    with pytest.raises(TypeError, match="cannot set positions"):
        pb.apply_path_matrix_to_matters([readonly], np.zeros((1, 6)))


def test_images_from_matters_lays_a_path_between_the_endpoints(no_pyeonclient):
    initial = FakeMatter([[0, 0, 0], [2.4, 0, 0]])
    final = FakeMatter([[0, 0, 0], [2.8, 0, 0]])
    images = pb.images_from_matters(
        initial, final, 2, calculator=EMT(), path_method="linear"
    )
    assert len(images) == 4
    np.testing.assert_allclose(
        images[1].get_positions()[1], [2.5333333, 0, 0], atol=1e-6
    )


def test_oracle_prefers_the_template_calculator(no_pyeonclient):
    template = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])
    template.calc = EMT()
    oracle = pb.oracle_from_matter_potential(
        FakeMatter([[0, 0, 0], [2.5, 0, 0]]), template_atoms=template
    )
    energy, gradient = oracle(template.get_positions().reshape(-1))
    assert np.isfinite(energy)
    assert gradient.shape == (6,)


def test_oracle_uses_a_calculator_bound_by_the_converter(fake_pyeonclient):
    def with_calc(matter, pbc=None):
        atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])
        atoms.calc = EMT()
        return atoms

    sys.modules["pyeonclient.ase_bridge"].matter_to_ase = with_calc
    oracle = pb.oracle_from_matter_potential(FakeMatter([[0, 0, 0], [2.5, 0, 0]]))
    energy, gradient = oracle(np.array([0, 0, 0, 2.6, 0, 0.0]))
    assert np.isfinite(energy)
    assert gradient.shape == (6,)


class _Gp:
    def __init__(self):
        self.rows = []

    def add_evaluated_observation(self, atoms, energy, forces):
        self.rows.append(
            (len(atoms), energy, np.array(forces), np.array(atoms.get_positions()))
        )


def test_oracle_falls_back_to_the_matter_potential(no_pyeonclient):
    matter = FakeMatter([[0, 0, 0], [2.5, 0, 0]])
    matter.potential_energy = -1.5
    matter.forces = np.array([[0.1, 0, 0], [-0.1, 0, 0]])
    gp = _Gp()
    oracle = pb.oracle_from_matter_potential(matter, gp=gp)
    energy, gradient = oracle(np.array([0, 0, 0, 2.6, 0, 0.0]))
    assert energy == -1.5
    np.testing.assert_allclose(gradient, [-0.1, 0, 0, 0.1, 0, 0])
    np.testing.assert_allclose(matter.positions[1], [2.5, 0, 0])
    assert gp.rows[0][0] == 2
    np.testing.assert_allclose(gp.rows[0][3][1], [2.6, 0, 0])
    plain = pb.oracle_from_matter_potential(matter)
    assert plain(np.zeros(6))[0] == -1.5
