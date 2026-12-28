# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""GP-centric class API smoke tests.

Exercises the architecture redesign: GaussianProcess as the
first-class object, GPNEB / GPDimer as drivers that consume it.
"""

from __future__ import annotations

import builtins
import importlib
import sys
import types

import numpy as np
import pytest


def _has_core() -> bool:
    try:
        import gpridge._core  # noqa

        return True
    except ImportError:
        return False


def _has_ase() -> bool:
    try:
        import ase  # noqa

        return True
    except ImportError:
        return False


pytestmark = pytest.mark.skipif(
    not _has_core(), reason="gpridge._core (nanobind module) not built"
)


# ---- Surrogate (config) -------------------------------------------------


def test_surrogate_fluent_chain_is_immutable():
    from gpridge.surrogate import Surrogate

    base = Surrogate.laplace_slice()
    with_delta = base.delta()
    with_rff = with_delta.rff(512)

    # Each call returns a new instance; base is unchanged
    assert base.use_delta_method is False
    assert with_delta.use_delta_method is True
    assert with_rff.use_delta_method is True
    assert with_rff.rff_features == 512
    assert base.rff_features == 0
    assert with_delta.rff_features == 0


def test_surrogate_label_is_compact():
    from gpridge.surrogate import Surrogate

    assert Surrogate.map().label == "map"
    assert Surrogate.map().hssvd().label == "map+hssvd+nonorm"
    assert Surrogate.laplace_slice().label == "lapslice+psis"
    assert (
        Surrogate.laplace_slice().delta().rff(512).hssvd().label
        == "lapslice+psis+delta+rff512+hssvd+nonorm"
    )


def test_surrogate_repr_uses_compact_label():
    from gpridge.surrogate import Surrogate

    assert repr(Surrogate.laplace_slice().delta()) == (
        "Surrogate('lapslice+psis+delta')"
    )


def test_surrogate_chain_validation():
    from gpridge.surrogate import Surrogate

    # delta() / rff() require laplace_slice base
    with pytest.raises(ValueError, match="requires Surrogate.laplace_slice"):
        Surrogate.map().delta()
    with pytest.raises(ValueError, match="requires Surrogate.laplace_slice"):
        Surrogate.map().psis()
    with pytest.raises(ValueError, match="requires Surrogate.laplace_slice"):
        Surrogate.map().rff(256)
    with pytest.raises(ValueError, match="unknown hyperparameter_mode"):
        Surrogate.map().with_hyperparameter_mode("bad")

    # rff(0) is OK on any chain (it just disables)
    Surrogate.map().rff(0)
    Surrogate.laplace_slice().rff(0)

    automatic = Surrogate.map().rff("auto")
    assert automatic.rff_features == -1
    assert automatic.rff_force_tol_fraction == 0.0
    assert "rffauto" in automatic.label
    assert "rffauto" in Surrogate.laplace_slice().rff("auto").label
    assert "rffauto" in Surrogate(uncertainty_mode="eb").rff("auto").label
    with pytest.raises(ValueError):
        Surrogate.map().rff("auto", force_tol_fraction=1.0)
    with pytest.raises(ValueError):
        Surrogate.map().rff("many")
    with pytest.raises(ValueError):
        Surrogate.map().rff(-1)
    with pytest.raises(ValueError):
        Surrogate.map().rff(True)

    from gpridge import GaussianProcessRegression
    from gpridge.gp import GaussianProcess

    gp_core = GaussianProcessRegression()
    automatic._apply_to_gpr_model(gp_core)
    assert gp_core.rff_feature_selection_auto() is True

    gp_auto = GaussianProcess(rff_features="auto", rff_force_tol_fraction=0.2)
    assert gp_auto.chain.rff_features == -1
    assert gp_auto.chain.rff_force_tol_fraction == pytest.approx(0.2)
    with pytest.raises(ValueError):
        GaussianProcess(rff_features="bogus")
    with pytest.raises(ValueError):
        GaussianProcess(rff_features=-1)
    with pytest.raises(ValueError):
        GaussianProcess(rff_features=True)
    with pytest.raises(ValueError):
        GaussianProcess(rff_features=0, rff_force_tol_fraction=1.5)
    chain = Surrogate.laplace_slice().psis(deterministic=False)
    assert chain.use_psis_laplace is True
    assert chain.use_psis_deterministic is False

    # negative rff features rejected
    with pytest.raises(ValueError, match="rff features must be >= 0"):
        Surrogate.laplace_slice().rff(-1)


# ---- GaussianProcess (first-class object) -------------------------------


def test_public_modules_reexport_class_api_under_coverage():
    import gpridge
    import gpridge.gp as gp_module

    gp_module = importlib.reload(gp_module)
    root = importlib.reload(gpridge)

    assert gp_module.__all__ == [
        "FitDiagnostics",
        "GaussianProcess",
        "NoiseReport",
        "Prediction",
        "TrainingSet",
    ]
    assert root.GaussianProcess is gp_module.GaussianProcess
    assert root.Prediction is gp_module.Prediction
    assert root.GPNEB.__name__ == "GPNEB"
    assert root.GPDimer.__name__ == "GPDimer"
    assert root.ase_potential.__name__ == "ase_potential"
    assert "GaussianProcess" in root.__all__
    assert "GPNEB" in root.__all__
    assert "GPRCalculator" in root.__all__


def test_public_gaussian_process_method_annotations_resolve():
    import inspect
    import typing

    from gpridge.gp import GaussianProcess

    public_methods = {
        name: member
        for name, member in GaussianProcess.__dict__.items()
        if not name.startswith("_") and inspect.isfunction(member)
    }
    assert public_methods
    for method in public_methods.values():
        typing.get_type_hints(method)


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_constructable_with_chain():
    from gpridge.gp import GaussianProcess
    from gpridge.surrogate import Surrogate

    gp = GaussianProcess(chain=Surrogate.laplace_slice().delta().rff(256))
    assert gp.chain.label == "lapslice+psis+delta+rff256"
    assert gp.is_fit is False
    assert gp.n_observations == 0


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_constructable_with_chemist_facing_uncertainty_options():
    from gpridge.gp import GaussianProcess

    gp = GaussianProcess(
        uncertainty="laplace",
        use_delta=True,
        rff_features=256,
        hyperparameters="hyperparameter_inla",
    )

    assert gp.chain.label == "lapslice+psis+delta+rff256"
    assert gp.chain.hyperparameter_mode == "inla"


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_constructable_with_explicit_psis_options():
    from gpridge.gp import GaussianProcess

    gp = GaussianProcess(
        uncertainty="laplace",
        psis=False,
        psis_deterministic=False,
        use_delta=True,
    )

    assert gp.chain.label == "lapslice+delta"
    assert gp.chain.use_psis_laplace is False
    assert gp.chain.use_psis_deterministic is False


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_rejects_psis_options_without_laplace_uncertainty():
    from gpridge.gp import GaussianProcess

    with pytest.raises(ValueError, match="psis requires uncertainty='laplace'"):
        GaussianProcess(uncertainty="map", psis=False)

    with pytest.raises(ValueError, match="psis_deterministic requires"):
        GaussianProcess(uncertainty="map", psis_deterministic=False)

    with pytest.raises(ValueError, match="psis requires uncertainty='laplace'"):
        GaussianProcess(uncertainty="bma", psis=False)

    with pytest.raises(ValueError, match="psis_deterministic requires"):
        GaussianProcess(uncertainty="bma", psis_deterministic=False)


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_constructable_with_non_laplace_uncertainty_option():
    from gpridge.gp import GaussianProcess

    gp = GaussianProcess(uncertainty="bma")

    assert gp.chain.label == "bma"


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_rejects_unknown_chemist_facing_uncertainty():
    from gpridge.gp import GaussianProcess

    with pytest.raises(ValueError, match="unknown uncertainty mode"):
        GaussianProcess(uncertainty="uncalibrated")


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_rejects_chain_mixed_with_chemist_facing_options():
    from gpridge.gp import GaussianProcess
    from gpridge.surrogate import Surrogate

    with pytest.raises(ValueError, match="pass either chain="):
        GaussianProcess(chain=Surrogate.map(), uncertainty="laplace")

    with pytest.raises(ValueError, match="pass either chain="):
        GaussianProcess(chain=Surrogate.map(), psis=False)


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_is_an_ase_calculator():
    """GaussianProcess inherits from ase.calculators.Calculator."""
    from ase.calculators.calculator import Calculator
    from gpridge.gp import GaussianProcess

    gp = GaussianProcess()
    assert isinstance(gp, Calculator)
    assert "energy" in gp.implemented_properties
    assert "forces" in gp.implemented_properties


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_predict_before_fit_raises():
    from ase import Atoms
    from gpridge.gp import GaussianProcess

    gp = GaussianProcess()
    atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])
    with pytest.raises(RuntimeError, match="GP not fit yet"):
        gp.predict(atoms)


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_refuses_stateful_operations_without_training(tmp_path):
    from gpridge.gp import GaussianProcess

    gp = GaussianProcess()
    state = tmp_path / "gp-state.npz"
    operations = [
        (gp.save, (state,)),
        (gp.train_marginal_likelihood, ()),
        (gp.append_fixed, ([],)),
        (gp.calibrate_forces, ([],)),
        (gp.calibrate_loo, ()),
        (gp.predict_batch, ([],)),
        (gp.predict_energy_variance_interval, ([],)),
        (gp.noise_floor_report, ()),
    ]
    for operation, arguments in operations:
        with pytest.raises(RuntimeError, match="GP not fit yet"):
            operation(*arguments)
    assert not state.exists()
    with pytest.raises(RuntimeError, match="requires template_atoms"):
        gp.energy([[0.0, 0.0, 0.0]])


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_predict_uses_internal_dispatch_hook():
    from ase import Atoms
    from gpridge.gp import GaussianProcess

    class FakeCoreGP:
        def __init__(self):
            self.dispatched_calls = 0

        def _predict_mean_observation(self, obs):
            self.dispatched_calls += 1
            obs.E = np.array([[3.25]])
            obs.G = np.array([[1.0, -2.0, 3.0, -4.0, 5.0, -6.0]])

        def calculate_potential(self, obs):
            raise AssertionError("wrapper must use dispatched predict")

    atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])
    gp = GaussianProcess()
    fake = FakeCoreGP()
    gp._gp = fake
    gp._is_fit = True

    energy, forces = gp.predict(atoms)

    assert energy == 3.25
    assert fake.dispatched_calls == 1
    np.testing.assert_allclose(forces, [[-1.0, 2.0, -3.0], [4.0, -5.0, 6.0]])


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_predict_with_uncertainty_returns_named_result():
    from ase import Atoms
    from gpridge.gp import GaussianProcess

    class FakeCoreGP:
        def __init__(self):
            self.mean_calls = 0
            self.variance_calls = 0

        def _predict_mean_observation(self, obs):
            self.mean_calls += 1
            obs.E = np.array([[3.25]])
            obs.G = np.array([[1.0, -2.0, 3.0, -4.0, 5.0, -6.0]])

        def _predict_variance_observation(self, obs):
            self.variance_calls += 1
            obs.E = np.array([[1.25]])
            obs.G = np.array([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]])

        def calculate_variance(self, obs):
            raise AssertionError("wrapper must use dispatched variance")

    atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])
    gp = GaussianProcess()
    fake = FakeCoreGP()
    gp._gp = fake
    gp._is_fit = True

    result = gp.predict_with_uncertainty(atoms)

    assert result.energy == 3.25
    assert result.energy_variance == 1.25
    assert result.energy_std == pytest.approx(np.sqrt(1.25))
    np.testing.assert_allclose(result.forces, [[-1.0, 2.0, -3.0], [4.0, -5.0, 6.0]])
    np.testing.assert_allclose(
        result.force_variance, [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
    )
    assert fake.mean_calls == 1
    assert fake.variance_calls == 1


def test_prediction_energy_std_is_optional():
    from gpridge.gp import Prediction

    result = Prediction(energy=0.0, forces=np.zeros((1, 3)))

    assert result.energy_std is None


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_uncertainty_is_energy_variance_alias():
    from ase import Atoms
    from gpridge.gp import GaussianProcess

    class FakeCoreGP:
        def _predict_variance_observation(self, obs):
            obs.E = np.array([[1.25]])
            obs.G = np.zeros((1, 6))

    atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])
    gp = GaussianProcess()
    gp._gp = FakeCoreGP()
    gp._is_fit = True

    assert gp.uncertainty(atoms) == 1.25
    assert gp.get_variance(atoms) == 1.25


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_calculate_sets_ase_results_from_predict():
    from ase import Atoms
    from gpridge.gp import GaussianProcess

    class FakeCoreGP:
        def _predict_mean_observation(self, obs):
            obs.E = np.array([[2.75]])
            obs.G = np.array([[1.0, -2.0, 3.0]])

    atoms = Atoms("Cu", positions=[[0, 0, 0]], cell=[10, 10, 10])
    gp = GaussianProcess()
    gp._gp = FakeCoreGP()
    gp._is_fit = True

    gp.calculate(atoms)

    assert gp.results["energy"] == 2.75
    np.testing.assert_allclose(gp.results["forces"], [[-1.0, 2.0, -3.0]])


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_to_observation_empty_uses_template_width():
    from ase import Atoms
    from gpridge.gp import GaussianProcess

    atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])
    gp = GaussianProcess(template_atoms=atoms)

    obs = gp.to_observation()

    assert obs.R.shape == (0, 6)
    assert obs.E.shape == (0, 1)
    assert obs.G.shape == (0, 6)


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_add_observation_stores_core_gradient_convention():
    from ase import Atoms
    from ase.calculators.calculator import Calculator
    from gpridge.gp import GaussianProcess

    class LinearOracle(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=None, system_changes=None):
            super().calculate(atoms, properties, system_changes)
            positions = self.atoms.get_positions()
            self.results["energy"] = 7.5
            self.results["forces"] = np.array([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]])
            assert positions.shape == (2, 3)

    atoms = Atoms("Cu2", positions=[[0, 0.5, 1.0], [2.0, 2.5, 3.0]], cell=[10, 10, 10])
    atoms.calc = LinearOracle()
    gp = GaussianProcess()

    gp.add_observation(atoms)
    obs = gp.to_observation()

    assert gp.n_observations == 1
    np.testing.assert_allclose(obs.R, [[0, 0.5, 1.0, 2.0, 2.5, 3.0]])
    np.testing.assert_allclose(obs.E, [[7.5]])
    np.testing.assert_allclose(obs.G, [[-1.0, 2.0, -3.0, 4.0, -5.0, 6.0]])


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_observe_requires_energy_and_forces_together():
    from ase import Atoms
    from gpridge.gp import GaussianProcess

    atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])
    gp = GaussianProcess()

    with pytest.raises(ValueError, match="energy and forces"):
        gp.observe(atoms, energy=1.0)


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_observe_accepts_caller_supplied_energy_and_forces():
    from ase import Atoms
    from gpridge.gp import GaussianProcess

    atoms = Atoms("Cu", positions=[[1.0, 2.0, 3.0]], cell=[10, 10, 10])
    gp = GaussianProcess()

    assert gp.observe(atoms, energy=1.25, forces=np.array([[0.5, -0.25, 0.75]])) is gp

    obs = gp.to_observation()
    np.testing.assert_allclose(obs.E, [[1.25]])
    np.testing.assert_allclose(obs.G, [[-0.5, 0.25, -0.75]])


def test_invalid_measurement_preserves_rows_and_template():
    from ase import Atoms
    from gpridge.gp import GaussianProcess

    gp = GaussianProcess()
    with pytest.raises(ValueError, match="forces must have shape"):
        gp.observe(Atoms("He"), energy=1.0, forces=np.zeros((2, 3)))
    assert gp.n_observations == 0
    assert gp.to_observation().R.shape == (0, 0)

    pair = Atoms("H2", positions=[[0, 0, 0], [1.5, 0, 0]])
    forces = np.array([[1, 0, 0], [-1, 0, 0]])
    gp.observe(pair, energy=0.25, forces=forces)
    with pytest.raises(ValueError, match="forces must have shape"):
        gp.observe(pair, energy=1.0, forces=np.ones((3, 2)))
    with pytest.raises(ValueError, match="finite"):
        gp.observe(pair, energy=np.nan, forces=forces)
    with pytest.raises(ValueError, match="finite"):
        gp.observe(pair, energy=1.0, forces=np.full((2, 3), np.inf))
    pair.positions[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        gp.observe(pair, energy=1.0, forces=forces)
    obs = gp.to_observation()
    assert gp.n_observations == 1
    np.testing.assert_array_equal(obs.R, [[0, 0, 0, 1.5, 0, 0]])
    np.testing.assert_array_equal(obs.E, [[0.25]])
    np.testing.assert_array_equal(obs.G, -forces.reshape(1, 6))
    np.testing.assert_array_equal(gp.training_set.forces, forces[None])


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_add_evaluated_observation_does_not_query_calculator():
    from ase import Atoms
    from gpridge.gp import GaussianProcess

    class NonCachingOracle:
        def get_potential_energy(self, atoms=None, force_consistent=False):
            raise AssertionError("energy should be supplied by caller")

        def get_forces(self, atoms=None):
            raise AssertionError("forces should be supplied by caller")

    atoms = Atoms("Cu2", positions=[[0, 0.5, 1.0], [2.0, 2.5, 3.0]], cell=[10, 10, 10])
    atoms.calc = NonCachingOracle()
    forces = np.array([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]])
    gp = GaussianProcess()

    gp.add_evaluated_observation(atoms, energy=7.5, forces=forces)
    obs = gp.to_observation()

    assert gp.n_observations == 1
    np.testing.assert_allclose(obs.R, [[0, 0.5, 1.0, 2.0, 2.5, 3.0]])
    np.testing.assert_allclose(obs.E, [[7.5]])
    np.testing.assert_allclose(obs.G, [[-1.0, 2.0, -3.0, 4.0, -5.0, 6.0]])


def test_gp_calculate_requires_atoms():
    from gpridge.gp import GaussianProcess

    gp = GaussianProcess()
    with pytest.raises(ValueError, match="atoms required"):
        gp.calculate()


def test_gp_fit_from_atoms_requires_observations():
    from gpridge.gp import GaussianProcess

    gp = GaussianProcess()
    with pytest.raises(RuntimeError, match="no observations accumulated"):
        gp.fit_from_atoms([])


def test_gp_fit_requires_template_atoms_when_internal_state_is_incomplete():
    from gpridge.gp import GaussianProcess

    gp = GaussianProcess()
    gp._positions.append(np.zeros(3))
    gp._energies.append(0.0)
    gp._gradients.append(np.zeros(3))

    with pytest.raises(RuntimeError, match="template_atoms unknown"):
        gp.fit()


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gp_fit_from_atoms_builds_core_model_and_applies_chain(monkeypatch):
    from ase import Atoms
    from ase.calculators.calculator import Calculator
    import gpridge._core as core
    from gpridge.gp import GaussianProcess
    from gpridge.surrogate import Surrogate

    class LinearOracle(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=None, system_changes=None):
            super().calculate(atoms, properties, system_changes)
            self.results["energy"] = 1.25
            self.results["forces"] = np.array([[0.5, -0.25, 0.75]])

    created = []
    init_args = {}

    class FakeCoreGP:
        def __init__(self):
            self.calls = []
            created.append(self)

        def initialize(self, params, cfg):
            self.calls.append(("initialize", params, cfg))

        def set_hyperparameters(self, obs, cfg):
            self.calls.append(
                ("set_hyperparameters", obs.R.copy(), obs.E.copy(), obs.G.copy(), cfg)
            )

        def set_uncertainty_mode(self, mode):
            self.calls.append(("uncertainty_mode", mode))

        def set_use_psis_laplace(self, enabled):
            self.calls.append(("psis", enabled))

        def set_use_psis_deterministic_grid(self, enabled):
            self.calls.append(("psis_grid", enabled))

        def set_use_delta_method(self, enabled):
            self.calls.append(("delta", enabled))

        def set_delta_uh_min_diag(self, value):
            self.calls.append(("delta_uh_min_diag", value))

        def set_delta_max_ratio(self, value):
            self.calls.append(("delta_max_ratio", value))

        def set_rff_features_requested(self, count):
            self.calls.append(("rff", count))

        def set_hssvd_backend(self, enabled):
            self.calls.append(("hssvd", enabled))

        def set_disable_output_normalization(self, enabled):
            self.calls.append(("no_output_norm", enabled))

        def set_hyperparameter_optimization_mode(self, mode):
            self.calls.append(("hopt", mode))

        def optimize(self, obs):
            self.calls.append(("optimize", obs.R.copy()))

    def fake_initialize_atoms_config(cfg, mapped, positions, actdist, n_types):
        init_args["mapped"] = mapped.copy()
        init_args["positions"] = positions.copy()
        init_args["actdist"] = actdist
        init_args["n_types"] = n_types

    monkeypatch.setattr(core, "GaussianProcessRegression", FakeCoreGP)
    monkeypatch.setattr(core, "initialize_atoms_config", fake_initialize_atoms_config)

    atoms = Atoms("Cu", positions=[[1, 2, 3]], cell=[10, 10, 10])
    atoms.calc = LinearOracle()
    chain = Surrogate.laplace_slice().delta().rff(7).with_hyperparameter_mode("inla")
    gp = GaussianProcess(chain=chain)

    assert gp.fit_from_atoms([atoms]) is gp

    assert gp.is_fit is True
    assert gp.n_observations == 1
    assert gp._gp is created[0]
    np.testing.assert_array_equal(init_args["mapped"], [0])
    assert init_args["n_types"] == 1
    call_names = [call[0] for call in created[0].calls]
    assert call_names == [
        "initialize",
        "set_hyperparameters",
        "uncertainty_mode",
        "psis",
        "psis_grid",
        "delta",
        "delta_uh_min_diag",
        "delta_max_ratio",
        "rff",
        "hssvd",
        "no_output_norm",
        "hopt",
        "optimize",
    ]
    assert ("rff", 7) in created[0].calls
    assert ("delta", True) in created[0].calls
    assert ("delta_uh_min_diag", chain.delta_uh_min_diag) in created[0].calls
    assert ("delta_max_ratio", chain.delta_max_ratio) in created[0].calls


def test_gp_repr_reports_chain_observation_count_and_fit_state():
    from gpridge.gp import GaussianProcess
    from gpridge.surrogate import Surrogate

    gp = GaussianProcess(chain=Surrogate.laplace_slice().delta())

    assert repr(gp) == (
        "GaussianProcess(chain='lapslice+psis+delta', n_obs=0, fit=False)"
    )


# ---- GPNEB driver shape -------------------------------------------------


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpneb_constructor_accepts_image_list():
    """GPNEB takes a list of Atoms (matches ase.mep.NEB pattern)."""
    from ase import Atoms
    from gpridge.gp import GaussianProcess
    from gpridge.neb import GPNEB

    reactant = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])
    product = Atoms("Cu2", positions=[[0, 0, 0], [3.0, 0, 0]], cell=[10, 10, 10])
    intermediates = [reactant.copy() for _ in range(3)]
    images = [reactant] + intermediates + [product]

    class _DummyOracle:
        pass  # we won't call .run(), just check constructor wiring

    gp = GaussianProcess()
    neb = GPNEB(images, oracle=_DummyOracle(), gp=gp, climb=True)
    assert neb.n_images == 5
    assert neb.n_intermediate == 3
    assert neb.gp is gp  # GP shared (not copied)
    assert neb.climb is True
    assert "<not yet run>" in repr(neb)


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpneb_constructor_records_options_and_initial_metrics():
    from ase import Atoms
    from gpridge.gp import GaussianProcess
    from gpridge.neb import GPNEB

    images = [
        Atoms("Cu", positions=[[0, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu", positions=[[0.5, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu", positions=[[1.0, 0, 0]], cell=[10, 10, 10]),
    ]

    neb = GPNEB(
        images,
        oracle=None,
        gp=GaussianProcess(),
        use_idpp=False,
        verbose=False,
        theta_shift_skip_tol=0.02,
        theta_shift_skip_auto=True,
    )

    assert neb.use_idpp is False
    assert neb.verbose is False
    assert neb.theta_shift_skip_tol == 0.02
    assert neb.theta_shift_skip_auto is True
    assert neb.max_force_history == []
    assert np.isnan(neb.elapsed_s)
    assert neb.n_images == 3
    assert neb.n_intermediate == 1


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpneb_initial_path_matrix_keeps_intermediates():
    from ase import Atoms
    from gpridge.gp import GaussianProcess
    from gpridge.neb import GPNEB

    reactant = Atoms("Cu2", positions=[[0, 0, 0], [2.0, 0, 0]], cell=[10, 10, 10])
    middle = Atoms("Cu2", positions=[[0, 0.4, 0], [2.4, 0.6, 0]], cell=[10, 10, 10])
    product = Atoms("Cu2", positions=[[0, 0, 0], [3.0, 0, 0]], cell=[10, 10, 10])

    neb = GPNEB([reactant, middle, product], oracle=None, gp=GaussianProcess())
    path = neb._initial_path_matrix()

    assert path.shape == (3, 6)
    np.testing.assert_allclose(path[0], reactant.positions.reshape(-1))
    np.testing.assert_allclose(path[1], middle.positions.reshape(-1))
    np.testing.assert_allclose(path[2], product.positions.reshape(-1))


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpneb_interpolate_uses_cpp_path(monkeypatch):
    """Path init goes through nanobind free functions, not ASE NEB."""
    from ase import Atoms
    from gpridge.gp import GaussianProcess
    from gpridge.neb import GPNEB
    import gpridge.ase_bridge as ase_bridge

    calls = {}
    real = ase_bridge.images_from_endpoints

    def spy(*args, **kwargs):
        calls["method"] = kwargs.get("path_method", args[3] if len(args) > 3 else None)
        calls["spring"] = kwargs.get("spring_constant")
        return real(*args, **kwargs)

    monkeypatch.setattr(ase_bridge, "images_from_endpoints", spy)

    images = [
        Atoms("Cu", positions=[[0, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu", positions=[[0.5, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu", positions=[[1.0, 0, 0]], cell=[10, 10, 10]),
    ]
    neb = GPNEB(images, oracle=None, gp=GaussianProcess(), spring_constant=0.25)

    neb.interpolate("linear")

    assert calls.get("method") == "linear"
    assert calls.get("spring") == 0.25
    np.testing.assert_allclose(neb.images[0].positions, [[0, 0, 0]])
    np.testing.assert_allclose(neb.images[-1].positions, [[1.0, 0, 0]])


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpneb_rejects_image_count_mismatch():
    from ase import Atoms
    from gpridge.gp import GaussianProcess
    from gpridge.neb import GPNEB

    images = [
        Atoms("Cu2", positions=[[0, 0, 0], [2, 0, 0]]),
        Atoms("Cu3", positions=[[0, 0, 0], [2, 0, 0], [3, 0, 0]]),  # bad
        Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]]),
    ]
    with pytest.raises(ValueError, match="atoms"):
        GPNEB(images, oracle=None, gp=GaussianProcess())


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpneb_minimum_image_count():
    from ase import Atoms
    from gpridge.gp import GaussianProcess
    from gpridge.neb import GPNEB

    images = [
        Atoms("Cu", positions=[[0, 0, 0]]),
        Atoms("Cu", positions=[[1, 0, 0]]),
    ]  # only 2; need >=3
    with pytest.raises(ValueError, match="needs >= 3"):
        GPNEB(images, oracle=None, gp=GaussianProcess())


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpneb_repr_after_result_includes_summary_fields():
    from ase import Atoms
    from gpridge.gp import GaussianProcess
    from gpridge.neb import GPNEB

    images = [
        Atoms("Cu", positions=[[0, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu", positions=[[0.5, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu", positions=[[1.0, 0, 0]], cell=[10, 10, 10]),
    ]
    neb = GPNEB(images, oracle=None, gp=GaussianProcess(), verbose=False)
    neb.barrier_eV = 0.125
    neb.oracle_calls = 7
    neb.converged = True

    assert repr(neb) == (
        "GPNEB(n_images=3, chain='map', barrier_eV=0.1250, "
        "oracle_calls=7, converged=True)"
    )


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpneb_oracle_callback_records_evaluated_sample_once(monkeypatch):
    from ase import Atoms
    import gpridge._core as core
    from gpridge.gp import GaussianProcess
    from gpridge.neb import GPNEB

    class NonCachingOracle:
        def __init__(self):
            self.energy_calls = 0
            self.force_calls = 0

        def get_potential_energy(self, atoms=None, force_consistent=False):
            self.energy_calls += 1
            if self.energy_calls > 1:
                raise AssertionError("energy queried more than once")
            return 3.25

        def get_forces(self, atoms=None):
            self.force_calls += 1
            if self.force_calls > 1:
                raise AssertionError("forces queried more than once")
            return np.array([[0.5, -1.0, 1.5], [-2.0, 2.5, -3.0]])

    class _FakeNEBResult:
        converged = True
        oracle_calls = 1
        outer_iterations = 1
        max_energy_image = 1
        barrier_energy = 0.1
        max_force_history = [0.05]

        def __init__(self, path):
            self._path = path

        def image_positions(self, index):
            return self._path[index]

        def image_energies(self):
            return [0.0, 0.1, 0.0]

    class _FakeOCINEBResult:
        dimer_oracle_calls = 0
        mmf_bursts = 0

        def __init__(self, neb_result):
            self.neb_result = neb_result

    def _fake_run_ocineb(
        oracle,
        initial,
        final_state,
        n_images,
        cfg,
        oci_cfg,
        gp_params,
        atoms_config,
        gp=None,
        init_data=None,
    ):
        del initial, final_state, n_images, cfg, gp_params, atoms_config, gp, init_data
        assert oci_cfg.use_mmf is False
        assert oci_cfg.rg_minmode_dimer is False
        positions = np.array([0.0, 0.1, 0.2, 2.0, 2.1, 2.2])
        energy, gradient = oracle(positions)
        assert energy == pytest.approx(3.25)
        np.testing.assert_allclose(gradient, [-0.5, 1.0, -1.5, 2.0, -2.5, 3.0])
        return _FakeOCINEBResult(
            _FakeNEBResult(
                [
                    positions,
                    positions + 0.1,
                    positions + 0.2,
                ]
            )
        )

    monkeypatch.setattr(core, "run_ocineb", _fake_run_ocineb)

    images = [
        Atoms("Cu2", positions=[[0, 0, 0], [2, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu2", positions=[[0, 0.1, 0], [2.1, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu2", positions=[[0, 0, 0], [2.2, 0, 0]], cell=[10, 10, 10]),
    ]
    oracle = NonCachingOracle()
    gp = GaussianProcess(template_atoms=images[0])
    monkeypatch.setattr(gp, "fit", lambda: None)

    neb = GPNEB(images, oracle=oracle, gp=gp, verbose=False)

    assert neb.run(fmax=0.1, steps=1) is True
    assert oracle.energy_calls == 1
    assert oracle.force_calls == 1
    assert gp.n_observations == 1


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpneb_run_records_result_without_oracle_refit(monkeypatch):
    from ase import Atoms
    import gpridge._core as core
    from gpridge.gp import GaussianProcess
    from gpridge.neb import GPNEB

    class _FakeNEBResult:
        converged = False
        oracle_calls = 0
        outer_iterations = 2
        max_energy_image = 1
        barrier_energy = 0.4
        max_force_history = [0.3, 0.2]

        def __init__(self, path):
            self._path = path

        def image_positions(self, index):
            return self._path[index]

        def image_energies(self):
            return [0.0, 0.4, 0.1]

    class _FakeOCINEBResult:
        dimer_oracle_calls = 0
        mmf_bursts = 0

        def __init__(self, neb_result):
            self.neb_result = neb_result

    captured = {}

    def _fake_run_ocineb(
        oracle,
        initial,
        final_state,
        n_images,
        cfg,
        oci_cfg,
        gp_params,
        atoms_config,
        gp=None,
        init_data=None,
    ):
        del oracle, gp_params, gp, init_data
        captured["initial"] = initial.copy()
        captured["final"] = final_state.copy()
        captured["n_images"] = n_images
        captured["cfg"] = cfg
        captured["oci_cfg"] = oci_cfg
        captured["atoms_config"] = atoms_config
        path = [
            initial,
            np.array([0.0, 0.4, 0.0, 2.4, 0.4, 0.0]),
            final_state,
        ]
        return _FakeOCINEBResult(_FakeNEBResult(path))

    monkeypatch.setattr(core, "run_ocineb", _fake_run_ocineb)

    images = [
        Atoms("Cu2", positions=[[0, 0, 0], [2, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu2", positions=[[0, 0.2, 0], [2.2, 0.2, 0]], cell=[10, 10, 10]),
        Atoms("Cu2", positions=[[0, 0, 0], [2.8, 0, 0]], cell=[10, 10, 10]),
    ]
    gp = GaussianProcess(
        uncertainty="laplace",
        psis=False,
        template_atoms=images[0],
    )
    monkeypatch.setattr(
        gp,
        "fit",
        lambda: (_ for _ in ()).throw(AssertionError("empty GP must not refit")),
    )

    neb = GPNEB(images, oracle=None, gp=gp, verbose=False)

    assert (
        neb.run(
            fmax=0.2,
            steps=3,
            max_inner_iter_gp=4,
            inner_conv_tol=0.01,
            lbfgs_max_move=0.15,
            lbfgs_memory=7,
            lbfgs_inverse_curvature=0.02,
            lbfgs_finite_difference=1e-5,
            lbfgs_auto_scale=False,
            lbfgs_angle_reset=False,
            lbfgs_distance_reset=False,
            oie_hook_reparam=False,
            reparam_period=5,
            reparam_tol=0.4,
        )
        is False
    )
    assert captured["n_images"] == 1
    assert captured["cfg"].max_outer_iter == 3
    assert captured["cfg"].max_inner_iter_gp == 4
    assert captured["cfg"].inner_conv_tol == pytest.approx(0.01)
    assert captured["cfg"].lbfgs_max_move == pytest.approx(0.15)
    assert captured["cfg"].lbfgs_memory == 7
    assert captured["cfg"].band_engine == core.GPNEBConfig().band_engine
    assert captured["cfg"].lbfgs_inverse_curvature == pytest.approx(0.02)
    assert captured["cfg"].lbfgs_finite_difference == pytest.approx(1e-5)
    assert captured["cfg"].lbfgs_auto_scale is False
    assert captured["cfg"].lbfgs_angle_reset is False
    assert captured["cfg"].lbfgs_distance_reset is False
    assert captured["cfg"].oie_hook_reparam is False
    assert captured["cfg"].reparam_period == 5
    assert captured["cfg"].reparam_tol == pytest.approx(0.4)
    assert captured["cfg"].use_psis_laplace is False
    assert captured["oci_cfg"].use_mmf is False
    assert captured["oci_cfg"].rg_minmode_dimer is False
    assert captured["atoms_config"].positions.shape == (1, 6)
    assert neb.elapsed_s >= 0.0
    assert neb.oracle_calls == 0
    assert neb.outer_iterations == 2
    assert neb.max_energy_image == 1
    assert neb.barrier_eV == pytest.approx(0.4)
    assert neb.max_force_history == [0.3, 0.2]
    np.testing.assert_allclose(
        neb.images[1].positions,
        [[0.0, 0.4, 0.0], [2.4, 0.4, 0.0]],
    )


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpneb_prepare_threads_dest_minmode_dimer(monkeypatch):
    from ase import Atoms
    import gpridge._core as core
    from gpridge.gp import GaussianProcess
    from gpridge.neb import GPNEB

    class _FakeNEBResult:
        converged = False
        oracle_calls = 0
        outer_iterations = 0
        max_energy_image = 1
        barrier_energy = 0.0
        max_force_history = []

        def __init__(self, path):
            self._path = path

        def image_positions(self, index):
            return self._path[index]

        def image_energies(self):
            return [0.0, 0.0, 0.0]

    class _FakeOCINEBResult:
        dimer_oracle_calls = 0
        mmf_bursts = 0

        def __init__(self, neb_result):
            self.neb_result = neb_result

    captured = {}

    def _fake_run_ocineb(
        oracle,
        initial,
        final_state,
        n_images,
        cfg,
        oci_cfg,
        gp_params,
        atoms_config,
        gp=None,
        init_data=None,
    ):
        del oracle, gp_params, atoms_config, n_images, gp, init_data
        captured["oci_cfg"] = oci_cfg
        captured["cfg"] = cfg
        path = [initial, initial.copy(), final_state]
        return _FakeOCINEBResult(_FakeNEBResult(path))

    monkeypatch.setattr(core, "run_ocineb", _fake_run_ocineb)

    images = [
        Atoms("Cu2", positions=[[0, 0, 0], [2, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu2", positions=[[0, 0.2, 0], [2.2, 0.2, 0]], cell=[10, 10, 10]),
        Atoms("Cu2", positions=[[0, 0, 0], [2.8, 0, 0]], cell=[10, 10, 10]),
    ]
    gp = GaussianProcess(template_atoms=images[0])
    monkeypatch.setattr(gp, "fit", lambda: None)

    neb = GPNEB(
        images,
        oracle=None,
        gp=gp,
        verbose=False,
        rg_minmode_dimer=True,
        rgsaddle_library="librgsaddle.so",
    )
    neb.run(fmax=0.1, steps=1)
    assert captured["oci_cfg"].rg_minmode_dimer is True
    assert captured["cfg"].rgsaddle_library == "librgsaddle.so"


def test_gpneb_run_defaults_to_condition_driven_inner_relaxation():
    import inspect

    from gpridge.neb import GPNEB

    parameter = inspect.signature(GPNEB.run).parameters["max_inner_iter_gp"]
    assert parameter.default == 0


def test_gpneb_and_session_default_lbfgs_max_move_matches_gpnebconfig():
    import inspect

    from gpridge._core import GPNEBConfig
    from gpridge.neb import GPNEB
    from gpridge.session import GPNEBSession

    native = GPNEBConfig().lbfgs_max_move
    assert native == pytest.approx(0.1)
    assert inspect.signature(GPNEBSession.prepare).parameters[
        "lbfgs_max_move"
    ].default == pytest.approx(native)
    for method in (GPNEB.prepare, GPNEB.compute, GPNEB.run):
        assert inspect.signature(method).parameters[
            "lbfgs_max_move"
        ].default == pytest.approx(native)


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpneb_write_con_requires_finished_run(monkeypatch, tmp_path):
    from ase import Atoms
    from gpridge.gp import GaussianProcess
    from gpridge.neb import GPNEB

    fake_readcon = types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "readcon", fake_readcon)

    images = [
        Atoms("Cu", positions=[[0, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu", positions=[[0.5, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu", positions=[[1.0, 0, 0]], cell=[10, 10, 10]),
    ]
    neb = GPNEB(images, oracle=None, gp=GaussianProcess(), verbose=False)

    with pytest.raises(RuntimeError, match=r"call \.run"):
        neb.write_con(tmp_path / "chain.con")


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpneb_write_con_missing_readcon_raises(monkeypatch, tmp_path):
    from ase import Atoms
    from gpridge.gp import GaussianProcess
    from gpridge.neb import GPNEB

    real_import = builtins.__import__

    def import_without_readcon(name, *args, **kwargs):
        if name == "readcon":
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_readcon)
    monkeypatch.delitem(sys.modules, "readcon", raising=False)

    images = [
        Atoms("Cu", positions=[[0, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu", positions=[[0.5, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu", positions=[[1.0, 0, 0]], cell=[10, 10, 10]),
    ]
    neb = GPNEB(images, oracle=None, gp=GaussianProcess(), verbose=False)
    neb.barrier_eV = 1.0

    with pytest.raises(ImportError, match="requires the `readcon`"):
        neb.write_con(tmp_path / "chain.con")


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpneb_write_con_emits_readcon_frames(monkeypatch, tmp_path):
    from ase import Atoms
    from gpridge.gp import GaussianProcess
    from gpridge.neb import GPNEB

    written = {}

    class FakeAtom:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakeConFrame:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.energy = None
            self.neb_bead = None
            self.neb_band = None
            self.metadata = {}

        @classmethod
        def from_ase(cls, atoms):
            return cls(atoms=atoms)

        def set_energy(self, value):
            self.energy = value

        def set_neb_bead(self, value):
            self.neb_bead = value

        def set_neb_band(self, value):
            self.neb_band = value

        def set_string_metadata(self, key, value):
            self.metadata[key] = value

    def fake_write_con(path, frames):
        written["path"] = path
        written["frames"] = frames

    fake_readcon = types.SimpleNamespace(
        Atom=FakeAtom,
        ConFrame=FakeConFrame,
        write_con=fake_write_con,
    )
    monkeypatch.setitem(sys.modules, "readcon", fake_readcon)

    images = [
        Atoms("Cu", positions=[[0, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu", positions=[[0.33, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu", positions=[[0.66, 0, 0]], cell=[10, 10, 10]),
        Atoms("Cu", positions=[[1.0, 0, 0]], cell=[10, 10, 10]),
    ]
    for idx, image in enumerate(images):
        image.info["energy"] = float(idx)
    neb = GPNEB(images, oracle=None, gp=GaussianProcess(), verbose=False)
    neb.barrier_eV = 1.0
    neb.max_energy_image = 1

    out_path = tmp_path / "neb" / "chain.con"
    neb.write_con(out_path)

    assert written["path"] == str(out_path)
    assert len(written["frames"]) == 4
    assert [frame.energy for frame in written["frames"]] == [
        0.0,
        1.0,
        2.0,
        3.0,
    ]
    assert [frame.neb_bead for frame in written["frames"]] == [0, 1, 2, 3]
    assert [frame.neb_band for frame in written["frames"]] == [0, 0, 0, 0]
    assert [frame.metadata["role"] for frame in written["frames"]] == [
        "reactant",
        "saddle",
        "intermediate",
        "product",
    ]
    assert all(
        frame.metadata["generator"] == "gpneb:map" for frame in written["frames"]
    )


# ---- GPDimer driver shape -----------------------------------------------


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpdimer_constructor_shapes_match_neb():
    """Same constructor pattern as GPNEB: atoms + oracle + gp."""
    from ase import Atoms
    from gpridge.dimer import GPDimer
    from gpridge.gp import GaussianProcess

    saddle = Atoms(
        "Cu3", positions=[[0, 0, 0], [2, 0, 0], [4, 0, 0]], cell=[10, 10, 10]
    )
    gp = GaussianProcess()
    dimer = GPDimer(saddle, oracle=None, gp=gp)
    assert dimer.gp is gp
    assert dimer.warm_started is False  # gp wasn't pre-fit
    assert "<not yet run>" in repr(dimer)


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpdimer_default_orientation_is_seeded_and_scaled():
    from ase import Atoms
    from gpridge.dimer import GPDimer
    from gpridge.gp import GaussianProcess

    atoms = Atoms("Cu2", positions=[[0, 0, 0], [2, 0, 0]], cell=[10, 10, 10])

    first = GPDimer(atoms, oracle=None, gp=GaussianProcess(), seed=11)
    second = GPDimer(atoms, oracle=None, gp=GaussianProcess(), seed=11)

    np.testing.assert_allclose(first.orient, second.orient)
    assert first.orient.shape == (2, 3)
    assert np.linalg.norm(first.orient) == pytest.approx(0.01)


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpdimer_explicit_orientation_is_reshaped_without_rescaling():
    from ase import Atoms
    from gpridge.dimer import GPDimer
    from gpridge.gp import GaussianProcess

    atoms = Atoms("Cu2", positions=[[0, 0, 0], [2, 0, 0]], cell=[10, 10, 10])
    orient = np.array([0.0, 0.0, 0.2, 0.0, 0.3, 0.0])

    dimer = GPDimer(atoms, oracle=None, gp=GaussianProcess(), orient=orient)

    np.testing.assert_allclose(
        dimer.orient,
        [[0.0, 0.0, 0.2], [0.0, 0.3, 0.0]],
    )


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpdimer_force_callback_matches_core_wrapper_contract():
    from ase import Atoms
    from ase.calculators.calculator import Calculator
    from gpridge._core import PotentialWrapper, _test_force_call
    from gpridge.dimer import GPDimer
    from gpridge.gp import GaussianProcess

    class HarmonicOracle(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=None, system_changes=None):
            super().calculate(atoms, properties, system_changes)
            positions = self.atoms.get_positions()
            self.results["energy"] = 0.05 * float(np.sum(positions**2))
            self.results["forces"] = -0.1 * positions

    atoms = Atoms("Cu2", positions=[[1, 2, 3], [4, 5, 6]], cell=[10, 10, 10], pbc=True)
    gp = GaussianProcess(template_atoms=atoms)
    dimer = GPDimer(atoms, oracle=HarmonicOracle(), gp=gp)
    callback = dimer._make_force_callback()
    pot = PotentialWrapper(callback)

    positions = atoms.positions.copy()
    atnrs = atoms.get_atomic_numbers().astype(np.int32)
    box = atoms.cell.array
    energy, forces = _test_force_call(pot, positions, atnrs, box)

    np.testing.assert_allclose(energy, 0.05 * np.sum(positions**2))
    np.testing.assert_allclose(forces, -0.1 * positions)
    assert gp.n_observations == 1


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpdimer_force_callback_records_evaluated_sample_once():
    from ase import Atoms
    from gpridge.dimer import GPDimer
    from gpridge.gp import GaussianProcess

    class NonCachingOracle:
        def __init__(self):
            self.energy_calls = 0
            self.force_calls = 0

        def get_potential_energy(self, atoms=None, force_consistent=False):
            self.energy_calls += 1
            if self.energy_calls > 1:
                raise AssertionError("energy queried more than once")
            return 4.5

        def get_forces(self, atoms=None):
            self.force_calls += 1
            if self.force_calls > 1:
                raise AssertionError("forces queried more than once")
            return np.array([[1.0, 2.0, 3.0], [-4.0, -5.0, -6.0]])

    atoms = Atoms("Cu2", positions=[[1, 2, 3], [4, 5, 6]], cell=[10, 10, 10], pbc=True)
    oracle = NonCachingOracle()
    gp = GaussianProcess(template_atoms=atoms)
    dimer = GPDimer(atoms, oracle=oracle, gp=gp)
    callback = dimer._make_force_callback()

    positions = atoms.positions.copy()
    atomic_numbers = atoms.get_atomic_numbers().astype(np.int32)
    forces = np.zeros_like(positions)
    energy = callback(positions, atomic_numbers, forces, atoms.cell.array)

    assert energy == pytest.approx(4.5)
    np.testing.assert_allclose(forces, [[1.0, 2.0, 3.0], [-4.0, -5.0, -6.0]])
    assert oracle.energy_calls == 1
    assert oracle.force_calls == 1
    assert gp.n_observations == 1


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_neb_dimer_share_same_gp_instance():
    """The handoff is just: pass the same GaussianProcess object."""
    from ase import Atoms
    from gpridge.gp import GaussianProcess
    from gpridge.neb import GPNEB
    from gpridge.dimer import GPDimer
    from gpridge.surrogate import Surrogate

    images = [
        Atoms("Cu2", positions=[[0, 0, 0], [2, 0, 0]], cell=[10, 10, 10])
        for _ in range(4)
    ]
    saddle = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]], cell=[10, 10, 10])

    gp = GaussianProcess(chain=Surrogate.laplace_slice().delta())

    neb = GPNEB(images, oracle=None, gp=gp)
    dimer = GPDimer(saddle, oracle=None, gp=gp)

    # Same object, NOT copies
    assert neb.gp is dimer.gp
    assert neb.gp.chain is dimer.gp.chain


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpdimer_run_propagates_core_convergence(monkeypatch):
    from ase import Atoms
    import gpridge._core as core
    from gpridge.dimer import GPDimer
    from gpridge.gp import GaussianProcess

    seen = []

    class _ConvergedCoreDimer:
        def initialize(self, params, init_obs, init_middle, orient, cfg):
            self.init_middle = init_middle

        def get_gpr_model(self):
            return None

        def set_vibrational_stencil(self, mode):
            seen.append(mode)

        def execute(self, potential):
            return None

        def get_total_force_calls(self):
            return 4

        def get_iterations(self):
            return 2

        def get_final_energy(self):
            return -1.5

        def get_final_coord_of_mid_point(self):
            return np.array([0.25, 0.5, 0.75, 2.25, 2.5, 2.75])

        def get_converged(self):
            return True

    monkeypatch.setattr(core, "AtomicDimer", _ConvergedCoreDimer)

    atoms = Atoms("Cu2", positions=[[0, 0, 0], [2, 0, 0]], cell=[10, 10, 10])
    dimer = GPDimer(atoms, oracle=object(), gp=GaussianProcess())

    assert dimer.run(fmax=0.1, steps=2) is True
    assert seen == ["full"]
    assert dimer.converged is True
    assert dimer.oracle_calls == 4
    assert dimer.outer_iterations == 2
    assert dimer.energy_eV == -1.5
    np.testing.assert_allclose(
        dimer.atoms.positions,
        [[0.25, 0.5, 0.75], [2.25, 2.5, 2.75]],
    )


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpdimer_run_applies_chain_and_refits_shared_gp(monkeypatch):
    from ase import Atoms
    import gpridge._core as core
    from gpridge.dimer import GPDimer
    from gpridge.gp import GaussianProcess
    from gpridge.surrogate import Surrogate

    internal_calls = []

    class FakeInternalGP:
        def set_uncertainty_mode(self, value):
            internal_calls.append(("uncertainty", value))

        def set_use_psis_laplace(self, value):
            internal_calls.append(("psis", value))

        def set_use_psis_deterministic_grid(self, value):
            internal_calls.append(("psis_grid", value))

        def set_use_delta_method(self, value):
            internal_calls.append(("delta", value))

        def set_delta_uh_min_diag(self, value):
            internal_calls.append(("delta_uh_min_diag", value))

        def set_delta_max_ratio(self, value):
            internal_calls.append(("delta_max_ratio", value))

        def set_rff_features_requested(self, value):
            internal_calls.append(("rff", value))

        def set_hyperparameter_optimization_mode(self, value):
            internal_calls.append(("hopt", value))

        def set_hssvd_backend(self, value):
            internal_calls.append(("hssvd", value))

        def set_disable_output_normalization(self, value):
            internal_calls.append(("no_output_norm", value))

        def set_model_profile(self, value):
            internal_calls.append(("model_profile", value))

    seen = []

    class _CoreDimer:
        def initialize(self, params, init_obs, init_middle, orient, cfg):
            assert init_obs.R.shape == (1, 6)
            assert init_middle.R.shape == (1, 6)
            assert orient.shape == (1, 6)

        def get_gpr_model(self):
            return FakeInternalGP()

        def set_vibrational_stencil(self, mode):
            seen.append(mode)

        def execute(self, potential):
            return None

        def get_total_force_calls(self):
            return 3

        def get_iterations(self):
            return 1

        def get_final_energy(self):
            return 0.75

        def get_final_coord_of_mid_point(self):
            return np.array([])

        def get_converged(self):
            return False

    monkeypatch.setattr(core, "AtomicDimer", _CoreDimer)

    atoms = Atoms("Cu2", positions=[[0, 0, 0], [2, 0, 0]], cell=[10, 10, 10])
    gp = GaussianProcess(
        chain=(
            Surrogate.laplace_slice()
            .delta()
            .rff(3)
            .hssvd()
            .with_hyperparameter_mode("inla")
        ),
        template_atoms=atoms,
    )
    gp.add_evaluated_observation(atoms, energy=1.0, forces=np.ones((2, 3)))
    fit_calls = []
    monkeypatch.setattr(gp, "fit", lambda: fit_calls.append("fit") or gp)

    dimer = GPDimer(atoms, oracle=object(), gp=gp)

    assert dimer.run(fmax=0.1, steps=1) is False
    assert seen == ["full"]
    assert ("delta", True) in internal_calls
    assert ("delta_uh_min_diag", gp.chain.delta_uh_min_diag) in internal_calls
    assert ("delta_max_ratio", gp.chain.delta_max_ratio) in internal_calls
    assert ("rff", 3) in internal_calls
    assert ("hssvd", True) in internal_calls
    assert ("no_output_norm", True) in internal_calls
    assert not any(name == "model_profile" for name, _value in internal_calls)
    assert fit_calls == ["fit"]
    assert repr(dimer) == (
        "GPDimer(n_atoms=2, chain='lapslice+psis+delta+rff3+hssvd+nonorm', "
        "warm_started=False, energy_eV=0.7500, oracle_calls=3, "
        "converged=False)"
    )


@pytest.mark.skipif(not _has_ase(), reason="ase not installed")
def test_gpdimer_run_rejects_wrong_final_coordinate_width(monkeypatch):
    from ase import Atoms
    import gpridge._core as core
    from gpridge.dimer import GPDimer
    from gpridge.gp import GaussianProcess

    seen = []

    class _BadCoreDimer:
        def initialize(self, params, init_obs, init_middle, orient, cfg):
            return None

        def get_gpr_model(self):
            return None

        def set_vibrational_stencil(self, mode):
            seen.append(mode)

        def execute(self, potential):
            return None

        def get_final_coord_of_mid_point(self):
            return np.array([1.0, 2.0])

    monkeypatch.setattr(core, "AtomicDimer", _BadCoreDimer)

    atoms = Atoms("Cu", positions=[[0, 0, 0]], cell=[10, 10, 10])
    dimer = GPDimer(atoms, oracle=object(), gp=GaussianProcess())

    with pytest.raises(RuntimeError, match="final coordinate vector"):
        dimer.run(fmax=0.1, steps=1)
    assert seen == ["full"]
