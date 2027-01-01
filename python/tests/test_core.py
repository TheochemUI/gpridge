"""Tests for the core nanobind bindings."""

import numpy as np
import pytest

import gpridge
from gpridge._core import _validate_parameters


class TestEnums:
    def test_distance_metric_values(self):
        assert gpridge.DistanceMetricType.MAX_1D_LOG is not None
        assert gpridge.DistanceMetricType.RMSD is not None
        assert gpridge.DistanceMetricType.EMD is not None

    def test_debug_levels(self):
        assert int(gpridge.DebugLevels.DEBUG_L0) == 0
        assert int(gpridge.DebugLevels.DEBUG_L3) == 3

    def test_optimization_algorithms(self):
        assert gpridge.OptimizationAlgorithms.SCG_opt is not None
        assert gpridge.OptimizationAlgorithms.INLA_opt is not None
        assert not hasattr(gpridge.DistanceMetricType, "EUCLIDEAN")
        assert not hasattr(gpridge.DistanceMetricType, "PERIODIC")

    def test_frozen_moving(self):
        assert int(gpridge.FrozenAndMovingAtoms.MOVING_ATOM) == 0
        assert int(gpridge.FrozenAndMovingAtoms.FROZEN_ATOM) == 1


class TestObservation:
    def test_create_empty(self):
        obs = gpridge.Observation()
        assert obs is not None

    def test_set_fields(self):
        obs = gpridge.Observation()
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
        obs = gpridge.Observation()
        obs.R = np.ones((1, 6))
        obs.clear()
        assert np.asarray(obs.R).size == 0

    def test_reading_a_field_returns_a_view(self):
        obs = gpridge.Observation()
        obs.R = np.zeros((2, 3))
        view = obs.R
        view[0, 0] = 5.0
        obs.R[1, 1] = 7.0
        np.testing.assert_array_equal(obs.R, [[5.0, 0.0, 0.0], [0.0, 7.0, 0.0]])
        # The view keeps the Observation alive.
        del obs
        assert view[0, 0] == 5.0

    def test_assigning_a_field_copies_the_array(self):
        obs = gpridge.Observation()
        source = np.zeros((1, 3))
        obs.G = source
        source[0, 0] = 1.0
        assert obs.G[0, 0] == 0.0


class TestAtomsConfiguration:
    def test_create_empty(self):
        cfg = gpridge.AtomsConfiguration()
        assert cfg is not None

    def test_set_fields(self, simple_atoms_config):
        cfg = simple_atoms_config
        assert cfg.count_moving_atoms() == 2

    def test_clear(self, simple_atoms_config):
        cfg = simple_atoms_config
        cfg.clear()
        assert np.asarray(cfg.positions).size == 0

    def test_frozen_flags(self):
        cfg = gpridge.AtomsConfiguration()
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
                "es_dist_metric": gpridge.DistanceMetricType.RMSD,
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
        pot = gpridge.PotentialWrapper(harmonic_potential)
        assert pot is not None

    def test_none_callable_raises(self):
        with pytest.raises(Exception):
            gpridge.PotentialWrapper(None)

    def test_lambda(self):
        pot = gpridge.PotentialWrapper(lambda pos, atnrs, forces, box: 0.0)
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

        pot = gpridge.PotentialWrapper.from_rgpot(rgpot_style)
        positions, atnrs, box = self._inputs()
        energy, forces = pot.force(positions, atnrs, box)
        assert energy == pytest.approx(3.5)
        np.testing.assert_allclose(forces, 2.0)

    def test_tuple_return_converts_energy_variance_to_rms(self):
        def rgpot_style(positions, atomic_numbers, cell):
            pos = np.asarray(positions)
            return 7.25, np.full_like(pos, -4.0), 0.125

        pot = gpridge.from_rgpot(rgpot_style)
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

        pot = gpridge.PotentialWrapper.from_rgpot(rgpot_style)
        positions, atnrs, box = self._inputs()
        energy, forces, e_rms, f_rms = pot.force_with_uncertainty(positions, atnrs, box)
        assert energy == pytest.approx(2.5)
        np.testing.assert_allclose(forces, 1.5)
        assert e_rms == pytest.approx(np.sqrt(0.03))
        assert f_rms == pytest.approx(0.07)

    def test_none_raises(self):
        with pytest.raises(Exception):
            gpridge.PotentialWrapper.from_rgpot(None)

    def test_non_callable_raises(self):
        with pytest.raises(Exception):
            gpridge.PotentialWrapper.from_rgpot(object())

    def test_wraps_cpp_potential_base(self):
        from gpridge._core import _test_make_rgpot_base

        base = _test_make_rgpot_base()
        pot = gpridge.PotentialWrapper.from_rgpot(base)
        positions, atnrs, box = self._inputs()
        energy, forces, e_rms, f_rms = pot.force_with_uncertainty(positions, atnrs, box)
        assert energy == pytest.approx(3.5)
        np.testing.assert_allclose(forces, 2.0)
        assert e_rms == pytest.approx(np.sqrt(0.125))
        assert f_rms == pytest.approx(0.0)

    def test_from_rgpot_docstrings_describe_energy_variance(self):
        for doc in (
            gpridge.PotentialWrapper.from_rgpot.__doc__,
            gpridge.from_rgpot.__doc__,
        ):
            assert doc is not None
            assert "energy_variance" in doc
            assert "energy_noise_rms" not in doc


class TestDefaultParameters:
    def test_returns_dict(self):
        params = gpridge.default_parameters()
        assert isinstance(params, dict)

    def test_has_required_keys(self):
        params = gpridge.default_parameters()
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
        params = gpridge.default_parameters()
        assert params["use_alpha_k_predict_mean"] is True
        assert params["use_alpha_k_laplace_mean"] is True

    def test_runtime_gate_replacement_defaults(self):
        params = gpridge.default_parameters()
        assert params["laplace_skip_scg_threshold"] == 0.0
        assert params["use_training_geometry_handle"] is True
        assert params["use_rigid_null_deflation"] is False
        assert gpridge.default_gpr_parameters()["use_rigid_null_deflation"] is False
        gp = gpridge._core.GaussianProcessRegression()
        assert gp.rigid_null_deflation_enabled() is False
        if gpridge._core.backend_name() in {"scalapack", "slate"}:
            with pytest.raises(gpridge.InvalidArgumentError, match="ScaLAPACK"):
                gp.set_rigid_null_deflation(True)
            assert gp.rigid_null_deflation_enabled() is False
        else:
            gp.set_rigid_null_deflation(True)
            assert gp.rigid_null_deflation_enabled() is True
        gp.set_rigid_null_deflation(False)
        assert gp.rigid_null_deflation_enabled() is False
        assert gp.get_fit_rows() == 5
        gp.set_fit_rows(0)
        with pytest.raises(gpridge.InvalidArgumentError, match="fit rows"):
            gp.set_fit_rows(-1)
        assert gp.get_fit_rows() == 0
        gp.set_fit_rows(7)
        assert gp.get_fit_rows() == 7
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
        params = gpridge.default_parameters()
        assert isinstance(params["cell_dimensions"], np.ndarray)
        assert len(params["cell_dimensions"]) == 9
        assert isinstance(params["R_init"], np.ndarray)
        assert len(params["R_init"]) == 3

    def test_roundtrip_validates(self):
        params = gpridge.default_parameters()
        _validate_parameters(params)  # should not raise


class TestInitializeAtomsConfig:
    def test_all_moving(self):
        cfg = gpridge.AtomsConfiguration()
        cfg.positions = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
        cfg.is_frozen = np.array([[0, 0]], dtype=np.uint8)
        cfg.id = np.array([[0, 1]], dtype=np.uint32)
        cfg.atomic_nrs = np.array([[29, 29]], dtype=np.int32)

        atom_types = np.array([0, 0], dtype=np.uint32)
        R_init = cfg.positions.copy()

        gpridge.initialize_atoms_config(cfg, atom_types, R_init, 5.0, 1)
        assert cfg.count_moving_atoms() == 2

    def test_with_frozen(self):
        cfg = gpridge.AtomsConfiguration()
        cfg.positions = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 5.0, 0.0, 0.0]])
        cfg.is_frozen = np.array([[0, 0, 1]], dtype=np.uint8)
        cfg.id = np.array([[0, 1, 2]], dtype=np.uint32)
        cfg.atomic_nrs = np.array([[1, 1, 29]], dtype=np.int32)

        atom_types = np.array([0, 0, 1], dtype=np.uint32)
        # R_init: only moving atoms' coords
        R_init = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])

        gpridge.initialize_atoms_config(cfg, atom_types, R_init, 10.0, 2)
        assert cfg.count_moving_atoms() == 2

    def test_nonpositive_reinit_matches_fresh_seed_pair_count_and_matrix(self):
        # Moving atoms of types 0 and 1 at the origin and at y=-1. A frozen
        # atom of type 2 at x=1 and one of type 1 at x=8. A radius of 2
        # activates only the near atom, and nn_auto stays off so nn_frozen
        # remains 0. The second call drops that active set, turns nn_auto
        # on, sets nn_frozen back to 0, and uses a nonpositive distance.
        #
        # Each call resets the pair matrix and records the moving pair
        # (0, 1) first. The first call then records (0, 2) and (1, 2), so
        # 3. The second records (0, 2), (1, 1) and (1, 2) and finds (0, 1)
        # already present, so 4. One index per frozen type would give 2
        # and 3, and skipping the missing check on the second call 5. A
        # duplicate active atom does not add a pair type, so 3 and 4 do
        # not depend on clearing the active set.
        #
        # atoms_froz_active is not a Python attribute. The seeded count is
        # nn_frozen. Clearing the active set first seeds 2, one per
        # inactive frozen atom. Leaving the near atom active copies it
        # into the inactive set as well and seeds 3. A fresh configuration
        # with the same positions and flags is the oracle for the seed,
        # the pair count, and the pair indices. The pair-distance matrix
        # is that last comparison.
        distances = (0.0, -2.5)
        for distance in distances:
            cfg = gpridge.AtomsConfiguration()
            cfg.positions = np.array(
                [[0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 8.0, 0.0, 0.0]]
            )
            cfg.is_frozen = np.array([[0, 0, 1, 1]], dtype=np.uint8)
            cfg.id = np.array([[0, 1, 2, 3]], dtype=np.uint32)
            cfg.atomic_nrs = np.array([[1, 1, 1, 1]], dtype=np.int32)
            cfg.nn_auto = False
            atom_types = np.array([0, 1, 2, 1], dtype=np.uint32)
            moving = np.array([[0.0, 0.0, 0.0, 0.0, -1.0, 0.0]])

            gpridge.initialize_atoms_config(cfg, atom_types, moving, 2.0, 3)
            assert cfg.nn_frozen == 0
            assert cfg.n_pairtypes() == 3

            cfg.nn_auto = True
            cfg.nn_frozen = 0
            gpridge.initialize_atoms_config(cfg, atom_types, moving, distance, 3)

            fresh = gpridge.AtomsConfiguration()
            fresh.positions = cfg.positions.copy()
            fresh.is_frozen = cfg.is_frozen.copy()
            fresh.id = cfg.id.copy()
            fresh.atomic_nrs = cfg.atomic_nrs.copy()
            fresh.nn_auto = True
            fresh.nn_frozen = 0
            fresh.evict_frozen = cfg.evict_frozen
            gpridge.initialize_atoms_config(fresh, atom_types, moving, distance, 3)

            assert cfg.nn_frozen == fresh.nn_frozen == 2
            assert cfg.n_pairtypes() == fresh.n_pairtypes() == 4
            # Two frames of the two moving atoms. One frame against itself
            # is all zeros even when the active frozen atoms differ.
            rows = np.array(
                [
                    [0.0, 0.0, 0.0, 0.0, -1.0, 0.0],
                    [0.4, 0.1, 0.0, 0.2, -0.8, 0.05],
                ]
            )
            scales = np.ones(cfg.n_pairtypes())
            got = gpridge.pair_distance_matrix(rows, rows, cfg, scales)
            expect = gpridge.pair_distance_matrix(rows, rows, fresh, scales)
            np.testing.assert_allclose(got, expect, rtol=0, atol=0)
            assert not np.all(got == 0.0)

    def test_swapped_reinit_matches_fresh_nn_frozen_one_pair_and_matrix(self):
        # One moving atom at the origin, type 0. Frozen A, type 1, starts
        # at x = 1. Frozen B, type 2, starts at x = 10. Distance 2.0 and
        # the default nn_auto seed nn_frozen from the one atom inside the
        # radius. A then moves to x = 100 and B to x = 3. The second call
        # keeps that seeded count, so it takes the nearest-neighbour path
        # before the distance is read. A fresh configuration given the
        # swapped positions and those same flags is the oracle.
        atom_types = np.array([0, 1, 2], dtype=np.uint32)
        moving = np.array([[0.0, 0.0, 0.0]])
        first = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 10.0, 0.0, 0.0]
        swapped = [0.0, 0.0, 0.0, 100.0, 0.0, 0.0, 3.0, 0.0, 0.0]

        def make(positions, nn_frozen, nn_auto, evict_frozen):
            cfg = gpridge.AtomsConfiguration()
            cfg.positions = np.array([positions], dtype=float)
            cfg.is_frozen = np.array([[0, 1, 1]], dtype=np.uint8)
            cfg.id = np.array([[0, 1, 2]], dtype=np.uint32)
            cfg.atomic_nrs = np.array([[1, 1, 1]], dtype=np.int32)
            cfg.nn_frozen = nn_frozen
            cfg.nn_auto = nn_auto
            cfg.evict_frozen = evict_frozen
            return cfg

        cfg = make(first, 0, True, False)
        gpridge.initialize_atoms_config(cfg, atom_types, moving, 2.0, 3)
        assert cfg.nn_frozen == 1
        assert cfg.n_pairtypes() == 1

        cfg.positions = np.array([swapped], dtype=float)
        fresh = make(swapped, cfg.nn_frozen, cfg.nn_auto, cfg.evict_frozen)
        gpridge.initialize_atoms_config(cfg, atom_types, moving, 2.0, 3)
        gpridge.initialize_atoms_config(fresh, atom_types, moving, 2.0, 3)

        assert cfg.nn_frozen == fresh.nn_frozen
        assert cfg.n_pairtypes() == fresh.n_pairtypes() == 1
        rows = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        scales = np.ones(cfg.n_pairtypes())
        got = gpridge.pair_distance_matrix(rows, rows, cfg, scales)
        expect = gpridge.pair_distance_matrix(rows, rows, fresh, scales)
        np.testing.assert_allclose(got, expect, rtol=0, atol=0)
        assert not np.all(got == 0.0)

    def test_all_moving_reinit_matches_fresh_pair_matrix_and_six_projected(self):
        # The first call leaves the far frozen atom inactive. The second
        # call marks every atom moving. A fresh configuration with those
        # positions and flags has empty frozen sets, so a measured half
        # projects rigid motion. A leftover inactive atom is an anchor and
        # that projection is dropped. The pair-distance matrix reads the
        # active set, which the second call also has to drop.
        atom_types = np.array([0, 1, 2], dtype=np.uint32)
        first = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 8.0, 0.0, 0.0]
        moved = [0.0, 0.0, 0.0, 1.2, 0.1, 0.0, 0.2, 1.3, 0.15]

        def blank(positions, frozen, nn_auto, nn_frozen):
            cfg = gpridge.AtomsConfiguration()
            cfg.positions = np.array([positions], dtype=float)
            cfg.is_frozen = np.array([frozen], dtype=np.uint8)
            cfg.id = np.array([[0, 1, 2]], dtype=np.uint32)
            cfg.atomic_nrs = np.array([[1, 1, 1]], dtype=np.int32)
            cfg.nn_auto = nn_auto
            cfg.nn_frozen = nn_frozen
            return cfg

        cfg = blank(first, [0, 1, 1], False, 0)
        moving = np.array([[0.0, 0.0, 0.0]])
        gpridge.initialize_atoms_config(cfg, atom_types, moving, 2.0, 3)
        assert cfg.nn_frozen == 0
        assert cfg.n_pairtypes() == 1

        cfg.positions = np.array([moved], dtype=float)
        cfg.is_frozen = np.array([[0, 0, 0]], dtype=np.uint8)
        rows = np.array([moved], dtype=float)
        fresh = blank(moved, [0, 0, 0], cfg.nn_auto, cfg.nn_frozen)
        gpridge.initialize_atoms_config(cfg, atom_types, rows, 2.0, 3)
        gpridge.initialize_atoms_config(fresh, atom_types, rows, 2.0, 3)

        assert cfg.nn_frozen == fresh.nn_frozen
        assert cfg.n_pairtypes() == fresh.n_pairtypes()
        # Two distinct frames. A frame compared with itself is all zeros
        # whether or not a stale active atom is still in the set.
        other = np.array([[0.1, 0.2, 0.0, 1.0, 0.4, 0.1, 0.3, 1.1, 0.2]], dtype=float)
        scales = np.ones(cfg.n_pairtypes())
        got = gpridge.pair_distance_matrix(rows, other, cfg, scales)
        expect = gpridge.pair_distance_matrix(rows, other, fresh, scales)
        np.testing.assert_allclose(got, expect, rtol=0, atol=0)
        assert not np.all(got == 0.0)

        def half(config):
            params = gpridge.default_gpr_parameters()
            model = gpridge.GaussianProcessRegression()
            model.initialize(params, config)

            def bowl(x):
                v = np.asarray(x, dtype=float)
                return 0.5 * float(v @ v), v.copy()

            options = gpridge.HtstOptions()
            options.mode = gpridge.HtstMode.MEASURED
            return gpridge.htst_half(
                np.array(moved, dtype=float),
                gpridge.HtstKind.MINIMUM,
                model=model,
                oracle=bowl,
                options=options,
            )

        got_half = half(cfg)
        fresh_half = half(fresh)
        assert got_half.status == fresh_half.status == gpridge.HtstStatus.OK
        assert got_half.n_projected == fresh_half.n_projected == 6
        assert got_half.n_modes == fresh_half.n_modes

    def test_wrong_types_length_raises(self):
        cfg = gpridge.AtomsConfiguration()
        cfg.positions = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
        cfg.is_frozen = np.array([[0, 0]], dtype=np.uint8)
        cfg.id = np.array([[0, 1]], dtype=np.uint32)
        cfg.atomic_nrs = np.array([[29, 29]], dtype=np.int32)

        with pytest.raises(Exception):
            gpridge.initialize_atoms_config(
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
        from gpridge._core import _test_force_call

        pot = gpridge.PotentialWrapper(harmonic_potential)
        positions = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        atnrs = np.array([29, 29], dtype=np.int32)
        box = np.diag([10.0, 10.0, 10.0])

        energy, forces = _test_force_call(pot, positions, atnrs, box)

        expected_forces = -0.1 * positions
        expected_energy = 0.05 * np.sum(positions**2)

        np.testing.assert_allclose(forces, expected_forces)
        np.testing.assert_allclose(energy, expected_energy)

    def test_constant_forces_writeback(self):
        from gpridge._core import _test_force_call

        def const_potential(pos, atnrs, forces, box):
            forces[:] = 42.0
            return -1.5

        pot = gpridge.PotentialWrapper(const_potential)
        positions = np.zeros((3, 3))
        atnrs = np.array([1, 1, 1], dtype=np.int32)
        box = np.eye(3) * 10.0

        energy, forces = _test_force_call(pot, positions, atnrs, box)

        assert energy == -1.5
        np.testing.assert_allclose(forces, 42.0)

    def test_forces_not_all_zero(self, harmonic_potential):
        """The original bug: forces were silently dropped, leaving all zeros."""
        from gpridge._core import _test_force_call

        pot = gpridge.PotentialWrapper(harmonic_potential)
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
        cfg = gpridge.AtomsConfiguration()
        cfg.positions = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
        cfg.is_frozen = np.array([[0, 0]], dtype=np.uint8)
        cfg.id = np.arange(N_atoms, dtype=np.uint32).reshape(1, -1)
        cfg.atomic_nrs = np.array([[1, 1]], dtype=np.int32)

        atom_types = np.array([0, 0], dtype=np.uint32)
        R_init = cfg.positions.copy()
        gpridge.initialize_atoms_config(cfg, atom_types, R_init, 5.0, 1)

        # Synthetic harmonic observations (moving atoms only)
        rng = np.random.default_rng(42)
        R = rng.normal(0.0, 0.3, size=(n_obs, D))
        E = k / 2.0 * np.sum(R**2, axis=1, keepdims=True)
        G = k * R  # gradient of E = k/2 * r^2

        obs = gpridge.Observation()
        obs.R = R
        obs.E = E
        obs.G = G

        params = gpridge.default_gpr_parameters()
        return cfg, obs, params

    def test_create(self):
        gp = gpridge.GaussianProcessRegression()
        assert gp is not None

    def test_failed_optimizer_default(self):
        gp = gpridge.GaussianProcessRegression()
        assert gp.failed_optimizer is False

    def test_alpha_k_controls_default_on_and_roundtrip(self):
        cfg, _obs, params = self._make_config_and_obs(n_obs=2)

        gp = gpridge.GaussianProcessRegression()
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

        gp = gpridge.GaussianProcessRegression()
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

        gp = gpridge.GaussianProcessRegression()
        gp.initialize(params, cfg)
        gp.set_hyperparameters(obs, cfg)
        gp.optimize(obs)

        # Predict at a new point
        query = gpridge.Observation()
        query.R = np.array([[0.1, 0.0, 0.0, 0.0, 0.1, 0.0]])
        gp.calculate_potential(query)

        E_pred = np.asarray(query.E)
        G_pred = np.asarray(query.G)
        assert np.all(np.isfinite(E_pred)), f"E not finite: {E_pred}"
        assert np.all(np.isfinite(G_pred)), f"G not finite: {G_pred}"

    def test_predict_variance(self):
        cfg, obs, params = self._make_config_and_obs(n_obs=5)

        gp = gpridge.GaussianProcessRegression()
        gp.initialize(params, cfg)
        gp.set_hyperparameters(obs, cfg)
        gp.optimize(obs)

        query = gpridge.Observation()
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

    def test_multi_query_energy_is_a_column(self):
        """Energies from a multi-row query are one column, shape (n_queries, 1).

        Observation.E is documented as (N_obs, 1). predict, predict_variance
        and predict_full return that column, and calculate_potential /
        calculate_variance leave the same shape on the observation. A single
        query is (1, 1), which matches a row and a column, so this uses two
        queries. Indexing ``E[:, 0]`` is that column. A later predict does
        not rewrite an array already returned.
        """
        cfg, obs, params = self._make_config_and_obs(n_obs=5)
        params["max_iter"] = 20
        params["report_level"] = 0

        gp = gpridge.GaussianProcessRegression()
        gp.initialize(params, cfg)
        gp.set_hyperparameters(obs, cfg)
        gp.optimize(obs)

        queries = np.array(
            [
                [0.10, 0.00, 0.00, 0.00, 0.10, 0.00],
                [-0.20, 0.05, 0.00, 0.10, -0.05, 0.02],
            ],
            dtype=np.float64,
        )

        query = gpridge.Observation()
        query.R = queries.copy()
        gp.calculate_potential(query)
        energy = np.asarray(query.E)
        gradient = np.asarray(query.G)
        assert energy.shape == (queries.shape[0], 1)
        assert gradient.shape == queries.shape
        assert np.all(np.isfinite(energy))
        assert np.all(np.isfinite(gradient))

        returned_e, returned_g = gp.predict(queries)
        assert np.asarray(returned_e).shape == (queries.shape[0], 1)
        assert np.asarray(returned_g).shape == queries.shape
        np.testing.assert_allclose(returned_e, energy)
        np.testing.assert_allclose(returned_g, gradient)

        for i in range(queries.shape[0]):
            one = gpridge.Observation()
            one.R = queries[i : i + 1].copy()
            gp.calculate_potential(one)
            np.testing.assert_allclose(energy[i, 0], np.asarray(one.E).reshape(-1)[0])
            np.testing.assert_allclose(gradient[i], np.asarray(one.G).reshape(-1))

        # float32 is converted to the same float64 values numpy rounds to.
        # Fortran order and a reversed view keep each query's column.
        rounded = np.asarray(queries, dtype=np.float32).astype(np.float64)
        e32, g32 = gp.predict(queries.astype(np.float32))
        e_round, g_round = gp.predict(rounded)
        assert np.asarray(e32).shape == (queries.shape[0], 1)
        np.testing.assert_allclose(e32, e_round, rtol=0, atol=0)
        np.testing.assert_allclose(g32, g_round, rtol=0, atol=0)
        fortran = np.asfortranarray(queries)
        assert fortran.flags.f_contiguous and not fortran.flags.c_contiguous
        e_f, g_f = gp.predict(fortran)
        np.testing.assert_allclose(e_f, energy, rtol=0, atol=0)
        np.testing.assert_allclose(g_f, gradient, rtol=0, atol=0)
        reversed_queries = queries[::-1]
        assert not reversed_queries.flags.c_contiguous
        e_rev, g_rev = gp.predict(reversed_queries)
        assert np.asarray(e_rev).shape == (queries.shape[0], 1)
        np.testing.assert_allclose(e_rev[0, 0], energy[1, 0])
        np.testing.assert_allclose(e_rev[1, 0], energy[0, 0])
        np.testing.assert_allclose(g_rev[0], gradient[1])
        np.testing.assert_allclose(g_rev[1], gradient[0])

        var = gpridge.Observation()
        var.R = queries.copy()
        gp.calculate_variance(var)
        assert np.asarray(var.E).shape == (queries.shape[0], 1)
        assert np.asarray(var.G).shape == queries.shape
        e_var, g_var = gp.predict_variance(queries)
        assert np.asarray(e_var).shape == (queries.shape[0], 1)
        assert np.asarray(g_var).shape == queries.shape
        np.testing.assert_allclose(e_var, np.asarray(var.E))
        np.testing.assert_allclose(g_var, np.asarray(var.G))

        e_full, g_full, ve_full, vg_full = gp.predict_full(queries)
        assert np.asarray(e_full).shape == (queries.shape[0], 1)
        assert np.asarray(ve_full).shape == (queries.shape[0], 1)
        assert np.asarray(g_full).shape == queries.shape
        assert np.asarray(vg_full).shape == queries.shape
        np.testing.assert_allclose(e_full, energy)
        np.testing.assert_allclose(g_full, gradient)
        np.testing.assert_allclose(ve_full, np.asarray(var.E))
        np.testing.assert_allclose(vg_full, np.asarray(var.G))

        held = np.array(returned_e, copy=True)
        again_e, _again_g = gp.predict(queries * 0.5)
        np.testing.assert_array_equal(returned_e, held)
        assert not np.allclose(again_e, held)

    def test_posterior_alpha_and_configured_jitter(self):
        """Trained weights are an owned copy; jitter is the configured value."""
        cfg, obs, params = self._make_config_and_obs(n_obs=2)
        params["jitter_sigma2"] = 3.5e-4
        params["max_iter"] = 20
        params["report_level"] = 0
        n_obs, n_coords = obs.R.shape
        weight_len = n_obs * (1 + n_coords)

        fresh = gpridge.GaussianProcessRegression()
        assert fresh.get_jitter() == 1e-6
        with pytest.raises(ValueError, match="posterior weights"):
            fresh.get_alpha()

        gp_weights = None
        survivor = None
        for cls in (
            gpridge.GaussianProcessRegression,
            gpridge.StudentTProcessRegression,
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
            if cls is gpridge.GaussianProcessRegression:
                gp_weights = original
                survivor = owned
                survivor_model = gp

        del survivor_model
        assert survivor[0] == gp_weights[0] + 17.0
        assert np.all(np.isfinite(survivor))

        repeat = gpridge.GaussianProcessRegression()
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

        gp = gpridge.GaussianProcessRegression()
        gp.initialize(params, cfg)
        gp.set_hyperparameters(obs, cfg)
        gp.optimize(obs)

        # getNumberOfPotentialCalls should return an integer >= 0
        n_calls = gp.get_num_potential_calls()
        assert isinstance(n_calls, int)
        assert n_calls >= 0


class TestDefaultGPRParameters:
    def test_returns_dict(self):
        params = gpridge.default_gpr_parameters()
        assert isinstance(params, dict)

    def test_has_gp_keys(self):
        params = gpridge.default_gpr_parameters()
        required = ["sigma2", "magnSigma2", "optimization_alg", "max_iter"]
        for key in required:
            assert key in params, f"Missing key: {key}"

    def test_no_dimer_keys(self):
        params = gpridge.default_gpr_parameters()
        dimer_keys = ["dimer_sep", "T_dimer", "method_rot", "method_trans"]
        for key in dimer_keys:
            assert key not in params, f"Unexpected dimer key: {key}"

    def test_roundtrip_validates(self):
        params = gpridge.default_gpr_parameters()
        gpridge._validate_parameters(params)


class TestAtomicDimer:
    def test_create(self):
        dimer = gpridge.AtomicDimer()
        assert dimer is not None

    def test_atoms_config_attribute(self):
        dimer = gpridge.AtomicDimer()
        cfg = dimer.atoms_config
        assert cfg is not None
