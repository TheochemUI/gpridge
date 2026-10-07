"""Tests for potential energy surface adapters."""

import builtins

import numpy as np
import pytest

from gpr_optim._adapters import ase_potential

ase = pytest.importorskip("ase")


def test_atoms_configuration_preserves_isotope_masses():
    from ase import Atoms
    from gpr_optim._adapters import atoms_config_from_ase

    atoms = Atoms(
        "HCO",
        positions=[[0, 0, 0], [4, 0, 0], [0, 3, 0]],
        masses=[2.014, 13.003, 17.999],
    )
    config = atoms_config_from_ase(atoms)
    np.testing.assert_array_equal(config.atomic_masses, atoms.get_masses())


class TestASEPotential:
    def test_missing_ase_import_raises_actionable_error(self, monkeypatch):
        real_import = builtins.__import__

        def import_without_ase(name, *args, **kwargs):
            if name == "ase":
                raise ImportError("blocked for test")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", import_without_ase)

        with pytest.raises(ImportError, match="ASE is required"):
            ase_potential(object())

    def test_no_calculator_raises(self):
        from ase import Atoms

        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]])
        with pytest.raises(ValueError, match="no calculator"):
            ase_potential(atoms)

    def test_returns_callable(self):
        from ase import Atoms
        from ase.calculators.emt import EMT

        atoms = Atoms("Cu", positions=[[0, 0, 0]], pbc=False)
        atoms.calc = EMT()
        fn = ase_potential(atoms)
        assert callable(fn)

    def test_callback_signature(self):
        from ase.build import bulk
        from ase.calculators.emt import EMT

        atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
        atoms.calc = EMT()
        fn = ase_potential(atoms)

        N = len(atoms)
        positions = atoms.get_positions().copy()
        atomic_numbers = atoms.get_atomic_numbers()
        forces = np.zeros((N, 3))
        box = np.array(atoms.cell)

        energy = fn(positions, atomic_numbers, forces, box)

        assert isinstance(energy, float)
        assert forces.shape == (N, 3)
        assert not np.all(forces == 0.0)  # EMT should produce nonzero forces

    def test_energy_consistency(self):
        from ase.build import bulk
        from ase.calculators.emt import EMT

        atoms = bulk("Cu", "fcc", a=3.6, cubic=True)
        atoms.calc = EMT()

        ref_energy = atoms.get_potential_energy()
        ref_forces = atoms.get_forces().copy()

        fn = ase_potential(atoms)
        N = len(atoms)
        forces = np.zeros((N, 3))
        energy = fn(
            atoms.get_positions(),
            atoms.get_atomic_numbers(),
            forces,
            np.array(atoms.cell),
        )

        np.testing.assert_allclose(energy, ref_energy, rtol=1e-10)
        np.testing.assert_allclose(forces, ref_forces, rtol=1e-10)

    def test_positions_update_in_place(self):
        from ase import Atoms
        from ase.calculators.emt import EMT

        atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]], pbc=False)
        atoms.calc = EMT()
        fn = ase_potential(atoms)

        new_pos = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        forces = np.zeros((2, 3))
        fn(new_pos, np.array([29, 29]), forces, np.zeros((3, 3)))

        np.testing.assert_allclose(atoms.get_positions(), new_pos)
