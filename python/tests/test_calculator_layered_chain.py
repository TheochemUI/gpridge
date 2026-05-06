# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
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
        "MAP", "BMA", "LAPLACE", "LAPLACE_SLICE", "EB", "SVGD",
    }


def test_hyperparameter_mode_enum_exposed():
    from gpr_optim import HyperparameterOptimizationMode
    assert {m.name for m in HyperparameterOptimizationMode} >= {"SCG", "INLA"}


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
    initialize_atoms_config(cfg, np.array([0, 0], dtype=np.uint32),
                            cfg.positions.copy(), 5.0, 1)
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
