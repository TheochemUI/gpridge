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
        assert gpr_optim.OptimizationAlgorithms.INLA_opt is not None
        assert not hasattr(gpr_optim.DistanceMetricType, "EUCLIDEAN")
        assert not hasattr(gpr_optim.DistanceMetricType, "PERIODIC")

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

    def test_reading_a_field_returns_a_view(self):
        obs = gpr_optim.Observation()
        obs.R = np.zeros((2, 3))
        view = obs.R
        view[0, 0] = 5.0
        obs.R[1, 1] = 7.0
        np.testing.assert_array_equal(obs.R, [[5.0, 0.0, 0.0], [0.0, 7.0, 0.0]])
        # The view keeps the Observation alive.
        del obs
        assert view[0, 0] == 5.0

    def test_assigning_a_field_copies_the_array(self):
        obs = gpr_optim.Observation()
        source = np.zeros((1, 3))
        obs.G = source
        source[0, 0] = 1.0
        assert obs.G[0, 0] == 0.0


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

    def test_alpha_k_bool_fields(self):
        _validate_parameters(
            {
                "use_alpha_k_predict_mean": True,
                "use_alpha_k_laplace_mean": True,
            }
        )

    def test_runtime_gate_replacement_fields(self):
        _validate_parameters(
            {
                "laplace_skip_scg_threshold": 0.0,
                "use_training_geometry_handle": True,
                "profile_predict_mean": False,
                "profile_energy_split": False,
                "profile_gradient_split": False,
                "profile_dimer_times": False,
                "log_training_geometry": False,
                "log_rank_block_cholesky": False,
                "scalapack_block_size": 0,
                "scalapack_nprow": 0,
                "cutlass_plugin_path": "",
            }
        )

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


class TestFromRgpot:
    """Construct PotentialWrapper.from_rgpot without a heavy PES."""

    @staticmethod
    def _inputs(n=2):
        positions = np.arange(n * 3, dtype=np.float64).reshape(n, 3)
        atnrs = np.ones(n, dtype=np.int32)
        box = np.eye(3) * 10.0
        return positions, atnrs, box

    def test_pair_return(self):
        def rgpot_style(positions, atomic_numbers, cell):
            pos = np.asarray(positions)
            return 3.5, np.full_like(pos, 2.0)

        pot = gpr_optim.PotentialWrapper.from_rgpot(rgpot_style)
        positions, atnrs, box = self._inputs()
        energy, forces = pot.force(positions, atnrs, box)
        assert energy == pytest.approx(3.5)
        np.testing.assert_allclose(forces, 2.0)

    def test_tuple_return_converts_energy_variance_to_rms(self):
        def rgpot_style(positions, atomic_numbers, cell):
            pos = np.asarray(positions)
            return 7.25, np.full_like(pos, -4.0), 0.125

        pot = gpr_optim.from_rgpot(rgpot_style)
        positions, atnrs, box = self._inputs()
        energy, forces, e_rms, f_rms = pot.force_with_uncertainty(positions, atnrs, box)
        assert energy == pytest.approx(7.25)
        np.testing.assert_allclose(forces, -4.0)
        assert e_rms == pytest.approx(np.sqrt(0.125))
        assert f_rms == pytest.approx(0.0)

    def test_quad_return_preserves_both_noise_channels(self):
        def rgpot_style(positions, atomic_numbers, cell):
            pos = np.asarray(positions)
            return 2.5, np.full_like(pos, 1.5), 0.03, 0.07

        pot = gpr_optim.PotentialWrapper.from_rgpot(rgpot_style)
        positions, atnrs, box = self._inputs()
        energy, forces, e_rms, f_rms = pot.force_with_uncertainty(positions, atnrs, box)
        assert energy == pytest.approx(2.5)
        np.testing.assert_allclose(forces, 1.5)
        assert e_rms == pytest.approx(np.sqrt(0.03))
        assert f_rms == pytest.approx(0.07)

    def test_none_raises(self):
        with pytest.raises(Exception):
            gpr_optim.PotentialWrapper.from_rgpot(None)

    def test_non_callable_raises(self):
        with pytest.raises(Exception):
            gpr_optim.PotentialWrapper.from_rgpot(object())

    def test_wraps_cpp_potential_base(self):
        from gpr_optim._core import _test_make_rgpot_base

        base = _test_make_rgpot_base()
        pot = gpr_optim.PotentialWrapper.from_rgpot(base)
        positions, atnrs, box = self._inputs()
        energy, forces, e_rms, f_rms = pot.force_with_uncertainty(positions, atnrs, box)
        assert energy == pytest.approx(3.5)
        np.testing.assert_allclose(forces, 2.0)
        assert e_rms == pytest.approx(np.sqrt(0.125))
        assert f_rms == pytest.approx(0.0)

    def test_from_rgpot_docstrings_describe_energy_variance(self):
        for doc in (
            gpr_optim.PotentialWrapper.from_rgpot.__doc__,
            gpr_optim.from_rgpot.__doc__,
        ):
            assert doc is not None
            assert "energy_variance" in doc
            assert "energy_noise_rms" not in doc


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
            "use_alpha_k_predict_mean",
            "use_alpha_k_laplace_mean",
            "laplace_skip_scg_threshold",
            "use_training_geometry_handle",
            "profile_predict_mean",
            "profile_energy_split",
            "profile_gradient_split",
            "profile_dimer_times",
            "log_training_geometry",
            "log_rank_block_cholesky",
            "scalapack_block_size",
            "scalapack_nprow",
            "cutlass_plugin_path",
        ]
        for key in required:
            assert key in params, f"Missing key: {key}"

    def test_alpha_k_defaults_enabled(self):
        params = gpr_optim.default_parameters()
        assert params["use_alpha_k_predict_mean"] is True
        assert params["use_alpha_k_laplace_mean"] is True

    def test_runtime_gate_replacement_defaults(self):
        params = gpr_optim.default_parameters()
        assert params["laplace_skip_scg_threshold"] == 0.0
        assert params["use_training_geometry_handle"] is True
        assert params["use_rigid_null_deflation"] is False
        assert gpr_optim.default_gpr_parameters()["use_rigid_null_deflation"] is False
        gp = gpr_optim._core.GaussianProcessRegression()
        assert gp.rigid_null_deflation_enabled() is False
        gp.set_rigid_null_deflation(True)
        assert gp.rigid_null_deflation_enabled() is True
        gp.set_rigid_null_deflation(False)
        assert gp.rigid_null_deflation_enabled() is False
        assert params["profile_predict_mean"] is False
        assert params["profile_energy_split"] is False
        assert params["profile_gradient_split"] is False
        assert params["profile_dimer_times"] is False
        assert params["log_training_geometry"] is False
        assert params["log_rank_block_cholesky"] is False
        assert params["scalapack_block_size"] == 0
        assert params["scalapack_nprow"] == 0
        assert params["cutlass_plugin_path"] == ""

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


class TestGaussianProcessRegression:
    """Standalone GP model: construct → initialize → train → predict."""

    @staticmethod
    def _make_config_and_obs(n_obs=5, k=0.5):
        """Build a 2-atom all-moving config and synthetic harmonic data.

        Returns (atoms_config, obs, gpr_params) where obs contains n_obs
        observations drawn from a harmonic potential E = k/2 * sum(r^2).
        """
        N_atoms = 2
        n_moving = 2
        D = 3 * n_moving  # 6

        # Atoms configuration (all moving, single atom type)
        cfg = gpr_optim.AtomsConfiguration()
        cfg.positions = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
        cfg.is_frozen = np.array([[0, 0]], dtype=np.uint8)
        cfg.id = np.arange(N_atoms, dtype=np.uint32).reshape(1, -1)
        cfg.atomic_nrs = np.array([[1, 1]], dtype=np.int32)

        atom_types = np.array([0, 0], dtype=np.uint32)
        R_init = cfg.positions.copy()
        gpr_optim.initialize_atoms_config(cfg, atom_types, R_init, 5.0, 1)

        # Synthetic harmonic observations (moving atoms only)
        rng = np.random.default_rng(42)
        R = rng.normal(0.0, 0.3, size=(n_obs, D))
        E = k / 2.0 * np.sum(R**2, axis=1, keepdims=True)
        G = k * R  # gradient of E = k/2 * r^2

        obs = gpr_optim.Observation()
        obs.R = R
        obs.E = E
        obs.G = G

        params = gpr_optim.default_gpr_parameters()
        return cfg, obs, params

    def test_create(self):
        gp = gpr_optim.GaussianProcessRegression()
        assert gp is not None

    def test_failed_optimizer_default(self):
        gp = gpr_optim.GaussianProcessRegression()
        assert gp.failed_optimizer is False

    def test_alpha_k_controls_default_on_and_roundtrip(self):
        cfg, _obs, params = self._make_config_and_obs(n_obs=2)

        gp = gpr_optim.GaussianProcessRegression()
        gp.initialize(params, cfg)
        assert gp.get_use_alpha_k_predict_mean() is True
        assert gp.get_use_alpha_k_laplace_mean() is True

        gp.set_use_alpha_k_predict_mean(False)
        gp.set_use_alpha_k_laplace_mean(False)
        assert gp.get_use_alpha_k_predict_mean() is False
        assert gp.get_use_alpha_k_laplace_mean() is False

        params["use_alpha_k_predict_mean"] = False
        params["use_alpha_k_laplace_mean"] = False
        gp.initialize(params, cfg)
        assert gp.get_use_alpha_k_predict_mean() is False
        assert gp.get_use_alpha_k_laplace_mean() is False

    def test_runtime_gate_replacements_roundtrip(self):
        cfg, _obs, params = self._make_config_and_obs(n_obs=2)

        gp = gpr_optim.GaussianProcessRegression()
        gp.initialize(params, cfg)
        assert gp.get_laplace_skip_scg_threshold() == 0.0
        assert gp.get_objective_stationarity_skip_auto() is False
        assert gp.get_use_training_geometry_handle() is True
        assert gp.get_profile_predict_mean() is False
        assert gp.get_profile_energy_split() is False
        assert gp.get_profile_gradient_split() is False
        assert gp.get_log_training_geometry() is False
        assert gp.get_log_rank_block_cholesky() is False
        assert gp.get_scalapack_block_size() == 0
        assert gp.get_scalapack_nprow() == 0
        assert gp.get_cutlass_plugin_path() == ""

        gp.set_laplace_skip_scg_threshold(0.25)
        gp.set_objective_stationarity_skip_auto(True)
        gp.set_use_training_geometry_handle(False)
        gp.set_profile_predict_mean(True)
        gp.set_profile_energy_split(True)
        gp.set_profile_gradient_split(True)
        gp.set_log_training_geometry(True)
        gp.set_log_rank_block_cholesky(True)
        gp.set_scalapack_block_size(32)
        gp.set_scalapack_nprow(2)
        gp.set_cutlass_plugin_path("/tmp/libgpr_cutlass_gemm.so")
        assert gp.get_laplace_skip_scg_threshold() == 0.25
        assert gp.get_objective_stationarity_skip_auto() is True
        assert gp.get_use_training_geometry_handle() is False
        assert gp.get_profile_predict_mean() is True
        assert gp.get_profile_energy_split() is True
        assert gp.get_profile_gradient_split() is True
        assert gp.get_log_training_geometry() is True
        assert gp.get_log_rank_block_cholesky() is False
        assert gp.get_scalapack_block_size() == 32
        assert gp.get_scalapack_nprow() == 2
        assert gp.get_cutlass_plugin_path() == "/tmp/libgpr_cutlass_gemm.so"

        params["laplace_skip_scg_threshold"] = 0.5
        params["use_training_geometry_handle"] = False
        params["profile_predict_mean"] = True
        params["profile_energy_split"] = True
        params["profile_gradient_split"] = True
        params["log_training_geometry"] = True
        params["log_rank_block_cholesky"] = True
        params["scalapack_block_size"] = 16
        params["scalapack_nprow"] = 1
        params["cutlass_plugin_path"] = "/tmp/custom_cutlass.so"
        gp.initialize(params, cfg)
        assert gp.get_laplace_skip_scg_threshold() == 0.5
        assert gp.get_use_training_geometry_handle() is False
        assert gp.get_profile_predict_mean() is True
        assert gp.get_profile_energy_split() is True
        assert gp.get_profile_gradient_split() is True
        assert gp.get_log_training_geometry() is True
        assert gp.get_log_rank_block_cholesky() is False
        assert gp.get_scalapack_block_size() == 16
        assert gp.get_scalapack_nprow() == 1
        assert gp.get_cutlass_plugin_path() == "/tmp/custom_cutlass.so"

    def test_train_and_predict(self):
        cfg, obs, params = self._make_config_and_obs(n_obs=5)

        gp = gpr_optim.GaussianProcessRegression()
        gp.initialize(params, cfg)
        gp.set_hyperparameters(obs, cfg)
        gp.optimize(obs)

        # Predict at a new point
        query = gpr_optim.Observation()
        query.R = np.array([[0.1, 0.0, 0.0, 0.0, 0.1, 0.0]])
        gp.calculate_potential(query)

        E_pred = np.asarray(query.E)
        G_pred = np.asarray(query.G)
        assert np.all(np.isfinite(E_pred)), f"E not finite: {E_pred}"
        assert np.all(np.isfinite(G_pred)), f"G not finite: {G_pred}"

    def test_predict_variance(self):
        cfg, obs, params = self._make_config_and_obs(n_obs=5)

        gp = gpr_optim.GaussianProcessRegression()
        gp.initialize(params, cfg)
        gp.set_hyperparameters(obs, cfg)
        gp.optimize(obs)

        query = gpr_optim.Observation()
        positions = np.array([[0.1, 0.0, 0.0, 0.0, 0.1, 0.0]])
        query.R = positions
        gp.calculate_variance(query)

        E_var = np.asarray(query.E)
        G_var = np.asarray(query.G)
        assert E_var.shape == (positions.shape[0], 1)
        assert G_var.shape == positions.shape
        assert np.all(np.isfinite(E_var)), f"Energy variance not finite: {E_var}"
        assert np.all(np.isfinite(G_var)), f"Gradient variance not finite: {G_var}"

        E_returned, G_returned = gp.predict_variance(positions)
        assert np.asarray(E_returned).shape == (positions.shape[0], 1)
        assert np.asarray(G_returned).shape == positions.shape
        np.testing.assert_allclose(E_returned, E_var)
        np.testing.assert_allclose(G_returned, G_var)

    def test_posterior_alpha_and_configured_jitter(self):
        """Trained weights are an owned copy; jitter is the configured value."""
        cfg, obs, params = self._make_config_and_obs(n_obs=2)
        params["jitter_sigma2"] = 3.5e-4
        params["max_iter"] = 20
        params["report_level"] = 0
        n_obs, n_coords = obs.R.shape
        weight_len = n_obs * (1 + n_coords)

        fresh = gpr_optim.GaussianProcessRegression()
        assert fresh.get_jitter() == 1e-6
        with pytest.raises(ValueError, match="posterior weights"):
            fresh.get_alpha()

        gp_weights = None
        survivor = None
        for cls in (
            gpr_optim.GaussianProcessRegression,
            gpr_optim.StudentTProcessRegression,
        ):
            gp = cls()
            gp.initialize(params, cfg)
            assert gp.get_jitter() == 3.5e-4
            with pytest.raises(ValueError, match="posterior weights"):
                gp.get_alpha()
            gp.set_hyperparameters(obs, cfg)
            gp.optimize(obs)

            owned = np.asarray(gp.get_alpha())
            assert owned.shape == (weight_len,)
            assert owned.flags.writeable
            assert np.all(np.isfinite(owned))
            assert np.any(owned != 0.0)
            again = np.asarray(gp.get_alpha())
            np.testing.assert_array_equal(again, owned)
            assert not np.shares_memory(owned, again)

            original = owned.copy()
            owned[0] = original[0] + 17.0
            np.testing.assert_array_equal(np.asarray(gp.get_alpha()), original)
            assert gp.get_jitter() == 3.5e-4
            if cls is gpr_optim.GaussianProcessRegression:
                gp_weights = original
                survivor = owned
                survivor_model = gp

        del survivor_model
        assert survivor[0] == gp_weights[0] + 17.0
        assert np.all(np.isfinite(survivor))

        repeat = gpr_optim.GaussianProcessRegression()
        repeat.initialize(params, cfg)
        repeat.set_hyperparameters(obs, cfg)
        repeat.optimize(obs)
        np.testing.assert_array_equal(np.asarray(repeat.get_alpha()), gp_weights)

        kept = np.asarray(repeat.get_alpha())
        kept_values = kept.copy()
        params["jitter_sigma2"] = 8.0e-4
        repeat.initialize(params, cfg)
        assert repeat.get_jitter() == 8.0e-4
        np.testing.assert_array_equal(kept, kept_values)
        np.testing.assert_array_equal(np.asarray(repeat.get_alpha()), kept_values)
        kept[1] = kept_values[1] + 4.0
        np.testing.assert_array_equal(np.asarray(repeat.get_alpha()), kept_values)
        del repeat
        assert kept[1] == kept_values[1] + 4.0

    def test_num_potential_calls(self):
        cfg, obs, params = self._make_config_and_obs(n_obs=5)

        gp = gpr_optim.GaussianProcessRegression()
        gp.initialize(params, cfg)
        gp.set_hyperparameters(obs, cfg)
        gp.optimize(obs)

        # getNumberOfPotentialCalls should return an integer >= 0
        n_calls = gp.get_num_potential_calls()
        assert isinstance(n_calls, int)
        assert n_calls >= 0


class TestDefaultGPRParameters:
    def test_returns_dict(self):
        params = gpr_optim.default_gpr_parameters()
        assert isinstance(params, dict)

    def test_has_gp_keys(self):
        params = gpr_optim.default_gpr_parameters()
        required = ["sigma2", "magnSigma2", "optimization_alg", "max_iter"]
        for key in required:
            assert key in params, f"Missing key: {key}"

    def test_no_dimer_keys(self):
        params = gpr_optim.default_gpr_parameters()
        dimer_keys = ["dimer_sep", "T_dimer", "method_rot", "method_trans"]
        for key in dimer_keys:
            assert key not in params, f"Unexpected dimer key: {key}"

    def test_roundtrip_validates(self):
        params = gpr_optim.default_gpr_parameters()
        gpr_optim._validate_parameters(params)


class TestAtomicDimer:
    def test_create(self):
        dimer = gpr_optim.AtomicDimer()
        assert dimer is not None

    def test_atoms_config_attribute(self):
        dimer = gpr_optim.AtomicDimer()
        cfg = dimer.atoms_config
        assert cfg is not None
