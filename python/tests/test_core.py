"""Tests for the core nanobind bindings."""

import numpy as np
import pytest

import gpr_optim
from gpr_optim._core import _validate_parameters


class TestEnums:
    def test_distance_metric_values(self):
        assert gpr_optim.DistanceMetricType.MAX_1D_LOG is not None
        assert gpr_optim.DistanceMetricType.RMSD is not None
        assert gpr_optim.DistanceMetricType.EMD is not None

    def test_debug_levels(self):
        assert int(gpr_optim.DebugLevels.DEBUG_L0) == 0
        assert int(gpr_optim.DebugLevels.DEBUG_L3) == 3

    def test_optimization_algorithms(self):
        assert gpr_optim.OptimizationAlgorithms.SCG_opt is not None
        assert gpr_optim.OptimizationAlgorithms.ADAM_opt is not None

    def test_frozen_moving(self):
        assert int(gpr_optim.FrozenAndMovingAtoms.MOVING_ATOM) == 0
        assert int(gpr_optim.FrozenAndMovingAtoms.FROZEN_ATOM) == 1


class TestObservation:
    def test_create_empty(self):
        obs = gpr_optim.Observation()
        assert obs is not None

    def test_set_fields(self):
        obs = gpr_optim.Observation()
        R = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
        E = np.array([[0.5]])
        G = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]])
        obs.R = R
        obs.E = E
        obs.G = G
        np.testing.assert_allclose(np.asarray(obs.R), R)
        np.testing.assert_allclose(np.asarray(obs.E), E)
        np.testing.assert_allclose(np.asarray(obs.G), G)

    def test_clear(self):
        obs = gpr_optim.Observation()
        obs.R = np.ones((1, 6))
        obs.clear()
        assert np.asarray(obs.R).size == 0


class TestAtomsConfiguration:
    def test_create_empty(self):
        cfg = gpr_optim.AtomsConfiguration()
        assert cfg is not None

    def test_set_fields(self, simple_atoms_config):
        cfg = simple_atoms_config
        assert cfg.count_moving_atoms() == 2

    def test_clear(self, simple_atoms_config):
        cfg = simple_atoms_config
        cfg.clear()
        assert np.asarray(cfg.positions).size == 0

    def test_frozen_flags(self):
        cfg = gpr_optim.AtomsConfiguration()
        cfg.is_frozen = np.array([[1, 0, 1, 0]], dtype=np.uint8)
        assert cfg.count_moving_atoms() == 2


class TestValidateParameters:
    def test_empty_dict(self):
        _validate_parameters({})  # should not raise

    def test_scalar_int(self):
        _validate_parameters({"num_bigiter": 42})

    def test_scalar_double(self):
        _validate_parameters({"dimer_sep": 0.01})

    def test_string_field(self):
        _validate_parameters({"method_rot": "LBFGS_alg"})

    def test_bool_field(self):
        _validate_parameters({"use_prune": True})

    def test_array_field(self):
        _validate_parameters(
            {
                "cell_dimensions": np.array(
                    [10, 0, 0, 0, 10, 0, 0, 0, 10], dtype=float
                ),
            }
        )

    def test_enum_field(self):
        _validate_parameters(
            {
                "es_dist_metric": gpr_optim.DistanceMetricType.RMSD,
            }
        )

    def test_unknown_key_raises(self):
        with pytest.raises(ValueError, match="Unknown parameter key"):
            _validate_parameters({"not_a_real_key": 42})

    def test_wrong_array_size_raises(self):
        with pytest.raises(Exception):
            _validate_parameters(
                {
                    "R_init": np.zeros(5),  # expects 3
                }
            )

    def test_multiple_fields(self):
        _validate_parameters(
            {
                "dimer_sep": 0.01,
                "T_dimer": 0.005,
                "num_bigiter": 100,
                "method_rot": "LBFGS_alg",
                "use_prune": False,
                "cell_dimensions": np.zeros(9),
            }
        )


class TestPotentialWrapper:
    def test_create_from_callable(self, harmonic_potential):
        pot = gpr_optim.PotentialWrapper(harmonic_potential)
        assert pot is not None

    def test_none_callable_raises(self):
        with pytest.raises(Exception):
            gpr_optim.PotentialWrapper(None)

    def test_lambda(self):
        pot = gpr_optim.PotentialWrapper(lambda pos, atnrs, forces, box: 0.0)
        assert pot is not None


class TestDefaultParameters:
    def test_returns_dict(self):
        params = gpr_optim.default_parameters()
        assert isinstance(params, dict)

    def test_has_required_keys(self):
        params = gpr_optim.default_parameters()
        required = [
            "dimer_sep",
            "T_dimer",
            "num_bigiter",
            "num_iter",
            "method_rot",
            "method_trans",
            "cell_dimensions",
        ]
        for key in required:
            assert key in params, f"Missing key: {key}"

    def test_array_types(self):
        params = gpr_optim.default_parameters()
        assert isinstance(params["cell_dimensions"], np.ndarray)
        assert len(params["cell_dimensions"]) == 9
        assert isinstance(params["R_init"], np.ndarray)
        assert len(params["R_init"]) == 3

    def test_roundtrip_validates(self):
        params = gpr_optim.default_parameters()
        _validate_parameters(params)  # should not raise


class TestInitializeAtomsConfig:
    def test_all_moving(self):
        cfg = gpr_optim.AtomsConfiguration()
        cfg.positions = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
        cfg.is_frozen = np.array([[0, 0]], dtype=np.uint8)
        cfg.id = np.array([[0, 1]], dtype=np.uint32)
        cfg.atomic_nrs = np.array([[29, 29]], dtype=np.int32)

        atom_types = np.array([0, 0], dtype=np.uint32)
        R_init = cfg.positions.copy()

        gpr_optim.initialize_atoms_config(cfg, atom_types, R_init, 5.0, 1)
        assert cfg.count_moving_atoms() == 2

    def test_with_frozen(self):
        cfg = gpr_optim.AtomsConfiguration()
        cfg.positions = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 5.0, 0.0, 0.0]])
        cfg.is_frozen = np.array([[0, 0, 1]], dtype=np.uint8)
        cfg.id = np.array([[0, 1, 2]], dtype=np.uint32)
        cfg.atomic_nrs = np.array([[1, 1, 29]], dtype=np.int32)

        atom_types = np.array([0, 0, 1], dtype=np.uint32)
        # R_init: only moving atoms' coords
        R_init = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])

        gpr_optim.initialize_atoms_config(cfg, atom_types, R_init, 10.0, 2)
        assert cfg.count_moving_atoms() == 2

    def test_wrong_types_length_raises(self):
        cfg = gpr_optim.AtomsConfiguration()
        cfg.positions = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
        cfg.is_frozen = np.array([[0, 0]], dtype=np.uint8)
        cfg.id = np.array([[0, 1]], dtype=np.uint32)
        cfg.atomic_nrs = np.array([[29, 29]], dtype=np.int32)

        with pytest.raises(Exception):
            gpr_optim.initialize_atoms_config(
                cfg,
                np.array([0, 0, 0], dtype=np.uint32),
                cfg.positions.copy(),
                5.0,
                1,
            )


class TestForcesWriteback:
    """Regression tests for PotentialWrapper forces writeback.

    Prior to the fix, nanobind's DLPack export could produce a copy of the
    forces buffer, so forces written in Python never reached the C++ side.
    """

    def test_harmonic_forces_roundtrip(self, harmonic_potential):
        from gpr_optim._core import _test_force_call

        pot = gpr_optim.PotentialWrapper(harmonic_potential)
        positions = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        atnrs = np.array([29, 29], dtype=np.int32)
        box = np.diag([10.0, 10.0, 10.0])

        energy, forces = _test_force_call(pot, positions, atnrs, box)

        expected_forces = -0.1 * positions
        expected_energy = 0.05 * np.sum(positions**2)

        np.testing.assert_allclose(forces, expected_forces)
        np.testing.assert_allclose(energy, expected_energy)

    def test_constant_forces_writeback(self):
        from gpr_optim._core import _test_force_call

        def const_potential(pos, atnrs, forces, box):
            forces[:] = 42.0
            return -1.5

        pot = gpr_optim.PotentialWrapper(const_potential)
        positions = np.zeros((3, 3))
        atnrs = np.array([1, 1, 1], dtype=np.int32)
        box = np.eye(3) * 10.0

        energy, forces = _test_force_call(pot, positions, atnrs, box)

        assert energy == -1.5
        np.testing.assert_allclose(forces, 42.0)

    def test_forces_not_all_zero(self, harmonic_potential):
        """The original bug: forces were silently dropped, leaving all zeros."""
        from gpr_optim._core import _test_force_call

        pot = gpr_optim.PotentialWrapper(harmonic_potential)
        positions = np.ones((2, 3))
        atnrs = np.array([1, 1], dtype=np.int32)
        box = np.eye(3) * 10.0

        _, forces = _test_force_call(pot, positions, atnrs, box)

        assert np.any(forces != 0.0), "Forces are all zero — writeback failed"


class TestAtomicDimer:
    def test_create(self):
        dimer = gpr_optim.AtomicDimer()
        assert dimer is not None

    def test_atoms_config_attribute(self):
        dimer = gpr_optim.AtomicDimer()
        cfg = dimer.atoms_config
        assert cfg is not None
