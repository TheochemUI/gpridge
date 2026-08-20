# SPDX-License-Identifier: MIT
# Copyright (c) 2022 Theochem @ Haskoli Islands
# See LICENSE for details.

"""Tests for preset parameters and ASE convenience helpers."""

import numpy as np
import pytest

import gpr_optim


class TestPresetParameters:
    def test_default_preset(self):
        params = gpr_optim.preset_parameters("default")
        default = gpr_optim.default_parameters()
        assert params == default

    def test_fast_preset(self):
        params = gpr_optim.preset_parameters("fast")
        assert params["num_bigiter"] == 3
        assert params["max_iter"] == 100
        assert params["tolerance_func"] == 1e-3

    def test_accurate_preset(self):
        params = gpr_optim.preset_parameters("accurate")
        assert params["num_bigiter"] == 20
        assert params["max_iter"] == 800
        assert params["tolerance_func"] == 1e-6

    def test_unknown_preset_raises(self):
        with pytest.raises(ValueError, match="Unknown preset"):
            gpr_optim.preset_parameters("nonexistent")

    def test_presets_are_independent(self):
        p1 = gpr_optim.preset_parameters("fast")
        p2 = gpr_optim.preset_parameters("fast")
        p1["max_iter"] = 9999
        assert p2["max_iter"] == 100

    def test_parameter_dict_equality_handles_numpy_and_shape_mismatches(self):
        params = gpr_optim.default_parameters()
        clone = gpr_optim.default_parameters()

        assert params == clone
        assert not (params == object())
        assert params.__ne__(object()) is NotImplemented

        missing_key = clone.copy()
        missing_key.pop("lambda")
        assert params != missing_key

        array_mismatch = clone.copy()
        array_mismatch["R_init"] = np.ones(3)
        assert params != array_mismatch

        scalar_mismatch = clone.copy()
        scalar_mismatch["max_iter"] = 999
        assert params != scalar_mismatch

    def test_run_dimer_wires_potential_and_core_dimer(self, monkeypatch):
        from gpr_optim import _api

        calls = {}

        class FakePotentialWrapper:
            def __init__(self, fn):
                self.fn = fn
                calls["wrapped_fn"] = fn

        class FakeAtomicDimer:
            def initialize(
                self, params, initial_obs, mid_point_obs, orientation, atoms_config
            ):
                calls["initialize"] = (
                    params,
                    initial_obs,
                    mid_point_obs,
                    orientation,
                    atoms_config,
                )

            def execute(self, potential):
                calls["execute"] = potential

        monkeypatch.setattr(_api, "PotentialWrapper", FakePotentialWrapper)
        monkeypatch.setattr(_api, "AtomicDimer", FakeAtomicDimer)

        params = {"max_iter": 1}
        initial_obs = object()
        mid_point_obs = object()
        orientation = np.array([[1.0, 0.0, 0.0]])
        atoms_config = object()

        def potential_fn(*args):
            return 0.0

        dimer = _api.run_dimer(
            params,
            initial_obs,
            mid_point_obs,
            orientation,
            atoms_config,
            potential_fn,
        )

        assert isinstance(dimer, FakeAtomicDimer)
        assert calls["wrapped_fn"] is potential_fn
        assert calls["execute"].fn is potential_fn
        assert calls["initialize"] == (
            params,
            initial_obs,
            mid_point_obs,
            orientation,
            atoms_config,
        )

    def test_run_dimer_accepts_existing_potential_wrapper(self, monkeypatch):
        from gpr_optim import _api

        calls = {}

        class FakePotentialWrapper:
            def __init__(self, fn=None):
                if fn is not None:
                    raise AssertionError("must not re-wrap an existing wrapper")

        class FakeAtomicDimer:
            def initialize(self, *args):
                calls["initialize"] = args

            def execute(self, potential):
                calls["execute"] = potential

        monkeypatch.setattr(_api, "PotentialWrapper", FakePotentialWrapper)
        monkeypatch.setattr(_api, "AtomicDimer", FakeAtomicDimer)

        existing = FakePotentialWrapper()
        dimer = _api.run_dimer(
            {"max_iter": 1},
            object(),
            object(),
            np.array([[1.0, 0.0, 0.0]]),
            object(),
            existing,
        )

        assert isinstance(dimer, FakeAtomicDimer)
        assert calls["execute"] is existing


class TestAtomsConfigFromASE:
    @pytest.fixture
    def ase_atoms(self):
        pytest.importorskip("ase")
        from ase import Atoms

        return Atoms("Cu3", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])

    def test_basic_conversion(self, ase_atoms):
        cfg = gpr_optim.atoms_config_from_ase(ase_atoms)
        assert cfg.positions.shape == (1, 9)
        assert cfg.is_frozen.shape == (1, 3)
        assert np.all(cfg.is_frozen == 0)

    def test_frozen_indices(self, ase_atoms):
        cfg = gpr_optim.atoms_config_from_ase(ase_atoms, frozen_indices=[0, 2])
        assert cfg.is_frozen[0, 0] == 1
        assert cfg.is_frozen[0, 1] == 0
        assert cfg.is_frozen[0, 2] == 1

    def test_positions_match(self, ase_atoms):
        cfg = gpr_optim.atoms_config_from_ase(ase_atoms)
        np.testing.assert_allclose(cfg.positions[0, :3], [0, 0, 0], atol=1e-15)
        np.testing.assert_allclose(cfg.positions[0, 3:6], [1, 0, 0], atol=1e-15)


class TestObservationFromASE:
    @pytest.fixture
    def ase_atoms_list(self):
        ase = pytest.importorskip("ase")
        from ase.calculators.emt import EMT

        atoms1 = ase.Atoms("Cu2", positions=[[0, 0, 0], [2, 0, 0]])
        atoms1.calc = EMT()
        atoms1.get_potential_energy()

        atoms2 = ase.Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])
        atoms2.calc = EMT()
        atoms2.get_potential_energy()

        return [atoms1, atoms2]

    def test_shapes(self, ase_atoms_list):
        obs = gpr_optim.observation_from_ase(ase_atoms_list)
        assert obs.R.shape == (2, 6)
        assert obs.E.shape == (2, 1)
        assert obs.G.shape == (2, 6)

    def test_energy_nonzero(self, ase_atoms_list):
        obs = gpr_optim.observation_from_ase(ase_atoms_list)
        assert obs.E[0, 0] != 0.0
        assert obs.E[1, 0] != 0.0
        assert obs.E[0, 0] != obs.E[1, 0]
