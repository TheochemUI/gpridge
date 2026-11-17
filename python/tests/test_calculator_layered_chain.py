# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Layered-chain knobs (uncertainty_mode / PSIS / INLA-Delta / RFF)
exposed through the Python GPRCalculator API.

These tests verify the bound enums are addressable from Python and
that GPRCalculator(uncertainty_mode='laplace-slice', ...) doesn't
choke when ASE drives it through a vanilla EMT inner loop. They are
NOT convergence tests -- the bench harness handles those.
"""

from __future__ import annotations

import numpy as np
import pytest


def _has_gpr_optim_core() -> bool:
    try:
        from gpr_optim import _core  # noqa: F401

        return True
    except ImportError:
        return False


def _has_ase() -> bool:
    try:
        import ase  # noqa: F401

        return True
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(
    not _has_gpr_optim_core(),
    reason="gpr_optim._core (nanobind module) not built",
)


def test_uncertainty_mode_enum_exposed():
    """The bound UncertaintyMode enum carries every CLI label."""
    from gpr_optim import UncertaintyMode

    assert {m.name for m in UncertaintyMode} >= {
        "MAP",
        "BMA",
        "LAPLACE",
        "LAPLACE_SLICE",
        "EB",
        "SVGD",
    }


def test_hyperparameter_mode_enum_exposed():
    from gpr_optim import HyperparameterOptimizationMode

    assert {m.name for m in HyperparameterOptimizationMode} >= {"SCG", "INLA"}


def test_hyperparameter_objective_enum_exposed():
    from gpr_optim import HyperparameterObjectiveMode

    assert {m.name for m in HyperparameterObjectiveMode} >= {"NLML", "LOO"}


def test_acquisition_type_enum_exposes_default_oie_modes():
    from gpr_optim import AcquisitionType

    assert {m.name for m in AcquisitionType} >= {
        "MaxForce",
        "MaxVariance",
        "UCB",
        "ThompsonSampling",
        "IMSPE",
        "ExpectedImprovement",
    }


def _build_minimal_atoms_config():
    """Build a 2-atom config the GP can be initialize()'d against.

    Mirrors python/tests/test_core.py::TestInitializeAtomsConfig::
    test_all_moving on a tiny Cu2 system; just enough state for GP
    setter wiring tests, not a meaningful chemistry fixture.
    """
    import numpy as np
    from gpr_optim import AtomsConfiguration, initialize_atoms_config

    cfg = AtomsConfiguration()
    cfg.positions = np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
    cfg.is_frozen = np.array([[0, 0]], dtype=np.uint8)
    cfg.id = np.array([[0, 1]], dtype=np.uint32)
    cfg.atomic_nrs = np.array([[29, 29]], dtype=np.int32)
    initialize_atoms_config(
        cfg, np.array([0, 0], dtype=np.uint32), cfg.positions.copy(), 5.0, 1
    )
    return cfg


def test_gp_setters_callable_after_initialize():
    """After GP.initialize(...), the layered-chain setters accept the bound enums."""
    from gpr_optim import (
        GaussianProcessRegression,
        HyperparameterOptimizationMode,
        UncertaintyMode,
        default_gpr_parameters,
    )

    conf = _build_minimal_atoms_config()
    gp = GaussianProcessRegression()
    gp.initialize(default_gpr_parameters(), conf)

    # Layered chain: each setter is reachable + accepts the enum value.
    gp.set_uncertainty_mode(UncertaintyMode.LAPLACE_SLICE)
    gp.set_use_psis_laplace(True)
    gp.set_use_psis_deterministic_grid(True)
    gp.set_use_delta_method(True)
    gp.set_rff_features_requested(256)
    gp.set_hyperparameter_optimization_mode(HyperparameterOptimizationMode.SCG)


def test_gpneb_config_layered_knobs_roundtrip():
    from gpr_optim import (
        AcquisitionType,
        GPNEBConfig,
        HyperparameterObjectiveMode,
        HyperparameterOptimizationMode,
        UncertaintyMode,
    )

    cfg = GPNEBConfig()
    cfg.climbing_image_converged_only = False
    cfg.ci_activation_factor = 0.7
    cfg.unc_convergence = 0.02
    cfg.acquisition = AcquisitionType.IMSPE
    cfg.use_three_phase_picker = False
    cfg.restricted_variance_acquisition = True
    cfg.imspe_refit_skip_relative_tol = 0.04
    cfg.uncertainty_mode = UncertaintyMode.LAPLACE_SLICE
    cfg.use_psis_laplace = True
    cfg.use_psis_deterministic = False
    cfg.use_delta_method = True
    cfg.rff_features = 512
    cfg.disable_output_normalization = True
    cfg.use_hssvd_solver = True
    cfg.use_hssvd_objective_contractions = True
    cfg.hssvd_dual_chop_tol = 1.0e-6
    cfg.hssvd_dual_randomized_sketch = 5
    cfg.hssvd_dual_lapack_rrr = True
    cfg.hssvd_local_active_set_size = 7
    cfg.hssvd_local_posterior_active_set_size = 11
    cfg.per_image_min_train = 4
    cfg.per_image_knn = 9
    cfg.scalapack_block_size = 32
    cfg.scalapack_nprow = 2
    cfg.theta_shift_skip_tol = 0.05
    cfg.theta_shift_skip_auto = True
    cfg.hyperparameter_mode = HyperparameterOptimizationMode.SCG
    cfg.hyperparameter_objective = HyperparameterObjectiveMode.LOO
    cfg.max_inner_iter_gp = 123
    cfg.oie_fixed_point_measured_step = False
    cfg.oie_fixed_point_reparam = False
    cfg.oie_hook_reparam = False
    cfg.lbfgs_max_move = 0.07
    cfg.lbfgs_memory = 9
    cfg.reparam_period = 4
    cfg.reparam_tol = 0.3
    cfg.gp_tol_divisor = 4.0
    cfg.inner_unc_relative = 0.6

    assert cfg.climbing_image_converged_only is False
    assert cfg.ci_activation_factor == 0.7
    assert cfg.unc_convergence == 0.02
    assert cfg.acquisition == AcquisitionType.IMSPE
    assert cfg.use_three_phase_picker is False
    assert cfg.restricted_variance_acquisition is True
    assert cfg.imspe_refit_skip_relative_tol == 0.04
    assert cfg.uncertainty_mode == UncertaintyMode.LAPLACE_SLICE
    assert cfg.use_psis_laplace is True
    assert cfg.use_psis_deterministic is False
    assert cfg.use_delta_method is True
    assert cfg.rff_features == 512
    assert cfg.disable_output_normalization is True
    assert cfg.use_hssvd_solver is True
    assert cfg.use_hssvd_objective_contractions is True
    assert cfg.hssvd_dual_chop_tol == 1.0e-6
    assert cfg.hssvd_dual_randomized_sketch == 5
    assert cfg.hssvd_dual_lapack_rrr is True
    assert cfg.hssvd_local_active_set_size == 7
    assert cfg.hssvd_local_posterior_active_set_size == 11
    assert cfg.per_image_min_train == 4
    assert cfg.per_image_knn == 9
    assert cfg.scalapack_block_size == 32
    assert cfg.scalapack_nprow == 2
    assert cfg.theta_shift_skip_tol == 0.05
    assert cfg.theta_shift_skip_auto is True
    assert cfg.hyperparameter_mode == HyperparameterOptimizationMode.SCG
    assert cfg.hyperparameter_objective == HyperparameterObjectiveMode.LOO
    assert cfg.max_inner_iter_gp == 123
    assert cfg.oie_fixed_point_measured_step is False
    assert cfg.oie_fixed_point_reparam is False
    assert cfg.oie_hook_reparam is False
    assert cfg.lbfgs_max_move == 0.07
    assert cfg.lbfgs_memory == 9
    assert cfg.reparam_period == 4
    assert cfg.reparam_tol == 0.3
    assert cfg.gp_tol_divisor == 4.0
    assert cfg.inner_unc_relative == 0.6


def test_rff_feature_selection_is_opt_in():
    from gpr_optim import GPNEBConfig, GPRCalculator, GaussianProcessRegression

    model = GaussianProcessRegression()
    assert model.rff_feature_selection_auto() is False
    model.enable_rff_feature_selection(0.0)
    assert model.rff_feature_selection_auto() is True
    with pytest.raises(ValueError):
        model.enable_rff_feature_selection(1.0)
    with pytest.raises(ValueError):
        model.set_rff_features_requested(-2)
    model.set_rff_features_requested(0)
    assert model.rff_feature_selection_auto() is False

    config = GPNEBConfig()
    config.rff_features = -1
    config.rff_force_tol_fraction = 0.1
    assert config.rff_features == -1
    assert config.rff_force_tol_fraction == pytest.approx(0.1)

    calc = GPRCalculator(
        object(), rff_features="auto", rff_force_tol_fraction=0.2
    )
    assert calc.rff_features == -1
    assert calc.rff_force_tol_fraction == pytest.approx(0.2)
    calc_gp = GaussianProcessRegression()
    calc._apply_layered_chain(calc_gp)
    assert calc_gp.rff_feature_selection_auto() is True

    with pytest.raises(ValueError):
        GPRCalculator(object(), rff_features="bogus")
    with pytest.raises(ValueError):
        GPRCalculator(object(), rff_features=-1)
    with pytest.raises(ValueError):
        GPRCalculator(object(), rff_features=True)
    with pytest.raises(ValueError):
        GPRCalculator(object(), rff_force_tol_fraction=1.0)


def test_gpneb_config_omits_removed_outer_count_activation_latch():
    from gpr_optim import GPNEBConfig

    cfg = GPNEBConfig()
    with pytest.raises(AttributeError):
        cfg.phase1_min_iter = 6


def test_surrogate_hssvd_projects_to_gpneb_config():
    from gpr_optim import (
        GPNEBConfig,
        HyperparameterOptimizationMode,
        UncertaintyMode,
    )
    from gpr_optim.surrogate import Surrogate

    cfg = GPNEBConfig()
    Surrogate.map().hssvd().with_hyperparameter_mode("scg")._apply_to_neb_config(cfg)

    assert cfg.uncertainty_mode == UncertaintyMode.MAP
    assert cfg.use_hssvd_solver is True
    assert cfg.disable_output_normalization is True
    assert cfg.hyperparameter_mode == HyperparameterOptimizationMode.SCG


def test_ocineb_config_dimer_knobs_roundtrip():
    from gpr_optim import OCINEBConfig

    cfg = OCINEBConfig()
    assert cfg.rg_minmode_dimer is False
    cfg.use_mmf = True
    cfg.rg_minmode_dimer = True
    cfg.max_steps = 321
    cfg.alignment_cos_tol = 0.9
    cfg.dimer_max_phases = 123
    cfg.dimer_max_inner_iter = 17
    cfg.dimer_max_rot_iter = 8
    cfg.dimer_eval_image1 = False
    cfg.keep_force_improving_burst = False
    cfg.initial_orient = np.array([1.0, 0.0, 0.0])
    cfg.perturb_along_tangent = 0.02
    cfg.max_burst_displacement = 0.8
    cfg.dimer_variance_tau_rel = 0.4
    cfg.dimer_variance_tau_abs = 0.01
    cfg.dimer_imspe_soft_threshold = 0.05
    cfg.dimer_imspe_history_size = 5

    assert cfg.use_mmf is True
    assert cfg.rg_minmode_dimer is True
    assert cfg.max_steps == 321
    assert cfg.alignment_cos_tol == 0.9
    assert cfg.dimer_max_phases == 123
    assert cfg.dimer_max_inner_iter == 17
    assert cfg.dimer_max_rot_iter == 8
    assert cfg.dimer_eval_image1 is False
    assert cfg.keep_force_improving_burst is False
    np.testing.assert_allclose(cfg.initial_orient, np.array([1.0, 0.0, 0.0]))
    assert cfg.perturb_along_tangent == 0.02
    assert cfg.max_burst_displacement == 0.8
    assert cfg.dimer_variance_tau_rel == 0.4
    assert cfg.dimer_variance_tau_abs == 0.01
    assert cfg.dimer_imspe_soft_threshold == 0.05
    assert cfg.dimer_imspe_history_size == 5


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_calculator_accepts_layered_chain_kwargs():
    """GPRCalculator __init__ accepts the layered-chain kwargs and stores them."""
    from gpr_optim import GPRCalculator

    class _NoopInner:
        """Stand-in inner calculator that doesn't need ASE results."""

        pass

    calc = GPRCalculator(
        inner_calc=_NoopInner(),
        uncertainty_mode="laplace-slice",
        use_psis_laplace=True,
        use_delta_method=True,
        rff_features=512,
        hyperparameter_mode="inla",
    )
    assert calc.uncertainty_mode == "laplace-slice"
    assert calc.use_psis_laplace is True
    assert calc.use_delta_method is True
    assert calc.rff_features == 512
    assert calc.hyperparameter_mode == "inla"


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_calculator_rejects_unknown_uncertainty_mode():
    """Bad uncertainty_mode raises at _apply_layered_chain (not __init__)."""
    from gpr_optim import (
        GaussianProcessRegression,
        GPRCalculator,
        default_gpr_parameters,
    )

    class _NoopInner:
        pass

    calc = GPRCalculator(
        inner_calc=_NoopInner(),
        uncertainty_mode="not-a-real-mode",
    )
    conf = _build_minimal_atoms_config()
    gp = GaussianProcessRegression()
    gp.initialize(default_gpr_parameters(), conf)
    with pytest.raises(ValueError, match="unknown uncertainty_mode"):
        calc._apply_layered_chain(gp)


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_calculator_stores_core_gradients_not_ase_forces():
    from gpr_optim import GPRCalculator

    class _NoopInner:
        pass

    calc = GPRCalculator(inner_calc=_NoopInner())
    forces = np.array([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]])
    calc.results = {"energy": -3.5, "forces": forces}

    calc._store_observation(np.zeros((2, 3)), atoms=None)

    np.testing.assert_allclose(calc._forces_history[0], -forces.reshape(-1))


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_calculator_predict_returns_ase_forces_from_core_gradient():
    from gpr_optim import GPRCalculator

    class _NoopInner:
        pass

    class _GradientModel:
        def calculate_potential(self, obs):
            obs.E[0, 0] = 2.5
            obs.G[0, :] = np.array([1.0, -2.0, 3.0, -4.0, 5.0, -6.0])

        def calculate_variance(self, obs):
            obs.E[0, 0] = 0.125

    calc = GPRCalculator(inner_calc=_NoopInner())
    calc._gpr_model = _GradientModel()

    energy, forces, variance = calc._predict_gpr(np.zeros((2, 3)), atoms=None)

    assert energy == 2.5
    assert variance == 0.125
    np.testing.assert_allclose(
        forces,
        [[-1.0, 2.0, -3.0], [4.0, -5.0, 6.0]],
    )


def test_observation_from_ase_stores_core_gradients():
    from gpr_optim._adapters import observation_from_ase

    class _Atoms:
        def __len__(self):
            return 2

        def get_positions(self):
            return np.array([[0.0, 0.1, 0.2], [1.0, 1.1, 1.2]])

        def get_potential_energy(self):
            return -1.25

        def get_forces(self):
            return np.array([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]])

    obs = observation_from_ase([_Atoms()])

    np.testing.assert_allclose(
        obs.G,
        [[-1.0, 2.0, -3.0, 4.0, -5.0, 6.0]],
    )
