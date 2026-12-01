# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Tests for GPRCalculator."""

import builtins
import importlib.util
from pathlib import Path

import numpy as np
import pytest


class TestGPRCalculator:
    @pytest.fixture
    def simple_system(self):
        pytest.importorskip("ase")
        from ase.calculators.emt import EMT
        from ase import Atoms

        atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])
        atoms.calc = EMT()
        return atoms

    def test_instantiation(self):
        pytest.importorskip("ase")
        from ase.calculators.emt import EMT
        from gpridge import GPRCalculator

        calc = GPRCalculator(inner_calc=EMT())
        assert calc.total_inner_calls == 0
        assert calc.total_gpr_calls == 0

    def test_from_rgpot_constructs_without_ase(self):
        from gpridge import GPRCalculator

        def rgpot_style(positions, atomic_numbers, cell):
            pos = np.asarray(positions)
            return 1.25, np.zeros_like(pos)

        calc = GPRCalculator.from_rgpot(rgpot_style)
        assert calc._rgpot_wrapper is not None
        assert calc.total_inner_calls == 0

    def test_import_without_ase_initializes_plain_object_state(self, monkeypatch):
        real_import = builtins.__import__

        def import_without_ase(name, *args, **kwargs):
            if name.startswith("ase"):
                raise ImportError("blocked for test")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", import_without_ase)

        module_path = Path(__file__).resolve().parents[1] / "gpridge" / "_calculator.py"
        spec = importlib.util.spec_from_file_location(
            "_gpridge_calculator_no_ase_test", module_path
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        calc = module.GPRCalculator(inner_calc=object())

        assert calc.results == {}
        assert calc.atoms is None
        assert calc.parameters == {}

    def test_calculate_requires_atoms_argument(self):
        from gpridge import GPRCalculator

        calc = GPRCalculator(inner_calc=object())

        with pytest.raises(ValueError, match="atoms argument"):
            calc.calculate()

    def test_trained_calculate_uses_gp_when_variance_is_below_threshold(self):
        from gpridge import GPRCalculator

        class _Atoms:
            def get_positions(self):
                return np.array([[1.0, 2.0, 3.0]])

        calc = GPRCalculator(inner_calc=object(), variance_threshold=0.5)
        calc._is_trained = True

        def predict_gpr(positions, atoms):
            np.testing.assert_allclose(positions, [[1.0, 2.0, 3.0]])
            assert atoms is not None
            return 1.25, np.array([[0.1, 0.2, 0.3]]), 0.25

        calc._predict_gpr = predict_gpr

        calc.calculate(_Atoms())

        assert calc.total_gpr_calls == 1
        assert calc.results["energy"] == 1.25
        np.testing.assert_allclose(calc.results["forces"], [[0.1, 0.2, 0.3]])

    def test_store_observation_trims_to_max_training_points(self):
        from gpridge import GPRCalculator

        calc = GPRCalculator(inner_calc=object(), max_training_points=1)
        calc.results = {"energy": 1.0, "forces": np.array([[1.0, 2.0, 3.0]])}
        calc._store_observation(np.array([[0.0, 0.0, 0.0]]), atoms=None)
        calc.results = {"energy": 2.0, "forces": np.array([[4.0, 5.0, 6.0]])}
        calc._store_observation(np.array([[1.0, 1.0, 1.0]]), atoms=None)

        assert calc._positions_history == [pytest.approx([1.0, 1.0, 1.0])]
        assert calc._energies_history == [2.0]
        np.testing.assert_allclose(calc._forces_history, [[-4.0, -5.0, -6.0]])

    def test_calculator_rejects_unknown_hyperparameter_mode(self):
        from gpridge import GPRCalculator

        class _CoreGP:
            def set_uncertainty_mode(self, value):
                pass

            def set_use_psis_laplace(self, value):
                pass

            def set_use_psis_deterministic_grid(self, value):
                pass

            def set_use_delta_method(self, value):
                pass

            def set_rff_features_requested(self, value):
                pass

            def set_hssvd_backend(self, value):
                pass

            def set_disable_output_normalization(self, value):
                pass

        calc = GPRCalculator(
            inner_calc=object(),
            uncertainty_mode="map",
            hyperparameter_mode="not-real",
        )

        with pytest.raises(ValueError, match="unknown hyperparameter_mode"):
            calc._apply_layered_chain(_CoreGP())

    def test_predict_gpr_uses_dispatch_hooks_when_available(self):
        from gpridge import GPRCalculator

        class _DispatchModel:
            def _predict_mean_observation(self, obs):
                obs.E[0, 0] = 3.5
                obs.G[0, :] = np.array([1.0, -2.0, 3.0])

            def _predict_variance_observation(self, obs):
                obs.E[0, 0] = -0.75

        calc = GPRCalculator(inner_calc=object())
        calc._gpr_model = _DispatchModel()

        energy, forces, variance = calc._predict_gpr(
            np.array([[0.0, 0.0, 0.0]]),
            atoms=None,
        )

        assert energy == 3.5
        assert variance == 0.75
        np.testing.assert_allclose(forces, [[-1.0, 2.0, -3.0]])

    def test_inner_calls_counted(self, simple_system):
        from gpridge import GPRCalculator
        from ase.calculators.emt import EMT

        calc = GPRCalculator(inner_calc=EMT(), retrain_interval=2)
        simple_system.calc = calc

        # First call always goes to inner calculator
        e1 = simple_system.get_potential_energy()
        assert calc.total_inner_calls == 1
        assert isinstance(e1, float)

    def test_forces_returned(self, simple_system):
        from gpridge import GPRCalculator
        from ase.calculators.emt import EMT

        calc = GPRCalculator(inner_calc=EMT(), retrain_interval=2)
        simple_system.calc = calc

        simple_system.get_potential_energy()
        f = simple_system.get_forces()
        assert f.shape == (2, 3)
        assert np.any(f != 0.0)

    def test_ase_applies_hookean_energy_and_forces_once(self, simple_system):
        from ase.constraints import Hookean
        from gpridge import GPRCalculator

        atoms = simple_system
        atoms.set_constraint(Hookean(a1=0, a2=1, k=3.0, rt=1.8))
        raw_energy = atoms.get_potential_energy(apply_constraint=False)
        raw_forces = atoms.get_forces(apply_constraint=False)
        energy = atoms.get_potential_energy()
        forces = atoms.get_forces()
        assert energy > raw_energy

        wrapped = GPRCalculator(inner_calc=atoms.calc)
        atoms.calc = wrapped
        assert atoms.get_potential_energy() == pytest.approx(energy)
        np.testing.assert_allclose(atoms.get_forces(), forces)
        assert atoms.get_potential_energy(apply_constraint=False) == pytest.approx(
            raw_energy
        )
        np.testing.assert_allclose(atoms.get_forces(apply_constraint=False), raw_forces)
        assert atoms.calc is wrapped
