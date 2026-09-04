# SPDX-License-Identifier: MIT
"""Parity checks for Python bindings vs C++ public enums / board helpers.

No PES evaluation. Skips only if the extension module is missing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("gpr_optim._core")

import gpr_optim
from gpr_optim import (
    AcquisitionType,
    DistanceMetricType,
    GPModelProfile,
    HyperparameterObjectiveMode,
    HyperparameterOptimizationMode,
    production_baker_gpneb_config,
    production_baker_high_level_kwargs,
    production_baker_nimages,
)


def test_hyperparameter_enums_include_c_plus_plus_values():
    assert hasattr(HyperparameterOptimizationMode, "SCG")
    assert hasattr(HyperparameterOptimizationMode, "INLA")
    assert hasattr(HyperparameterOptimizationMode, "MAP_LBFGS")
    assert hasattr(HyperparameterObjectiveMode, "NLML")
    assert hasattr(HyperparameterObjectiveMode, "LOO")
    assert hasattr(HyperparameterObjectiveMode, "LOCAL_LOO")


def test_gp_model_profile_enum():
    assert hasattr(GPModelProfile, "CHEMGP")
    assert hasattr(GPModelProfile, "GPRD_ZBL")
    assert hasattr(GPModelProfile, "EXTENDED")


def test_acquisition_type_includes_production_board():
    assert hasattr(AcquisitionType, "MaxVariance")
    assert hasattr(AcquisitionType, "TPE")
    assert hasattr(AcquisitionType, "PSBAX")


def test_production_baker_config_pins():
    cfg = production_baker_gpneb_config()
    assert cfg.model_profile == GPModelProfile.GPRD_ZBL
    assert cfg.acquisition == AcquisitionType.MaxVariance
    assert cfg.verbose is False
    # The band-refinement pins that carry the board to 24/24 on reference.
    assert cfg.band_refinement_max == 1
    assert cfg.band_certificate_force_scale == 1.0
    assert cfg.first_attempt_wall_seconds == 180.0
    assert production_baker_nimages() == 8
    hl = production_baker_high_level_kwargs()
    assert hl["acquisition"] == "max_variance"
    assert hl["use_mmf"] is False


def test_ocineb_config_binds_dest_minmode_dimer():
    cfg = gpr_optim.OCINEBConfig()
    assert cfg.dest_minmode_dimer is False
    cfg.dest_minmode_dimer = True
    assert cfg.dest_minmode_dimer is True


def test_gpneb_config_binds_rgsaddle_library():
    cfg = gpr_optim.GPNEBConfig()
    assert cfg.rgsaddle_library == ""
    cfg.rgsaddle_library = "librgsaddle.so"
    assert cfg.rgsaddle_library == "librgsaddle.so"


def test_dest_minmode_dimer_threaded_in_python_sources():
    root = Path(__file__).resolve().parents[2]
    cpp = (root / "python" / "gpr_optim" / "_core.cpp").read_text()
    pyi = (root / "python" / "gpr_optim" / "_core.pyi").read_text()
    session = (root / "python" / "gpr_optim" / "session.py").read_text()
    driver = (root / "python" / "gpr_optim" / "neb" / "_driver.py").read_text()
    assert "dest_minmode_dimer" in cpp
    assert "&gpr::neb::OCINEBConfig::dest_minmode_dimer" in cpp
    assert "DestMinMode::kOciBurstKind" in cpp
    assert "dest_minmode_dimer: bool" in pyi
    assert "dest_minmode_dimer" in session
    assert "oci_cfg.dest_minmode_dimer" in session
    assert "dest_minmode_dimer" in driver


def test_gpneb_config_exposes_band_refinement_fields():
    cfg = gpr_optim.GPNEBConfig()
    assert cfg.band_refinement_max == 0  # off by default -> plain runOCINEB
    cfg.band_refinement_max = 2
    cfg.band_certificate_force_scale = 0.5
    cfg.first_attempt_wall_seconds = 60.0
    assert cfg.band_refinement_max == 2
    assert cfg.band_certificate_force_scale == 0.5
    assert cfg.first_attempt_wall_seconds == 60.0


def test_gpneb_config_default_spring_matches_native():
    cfg = gpr_optim.GPNEBConfig()
    assert cfg.spring_constant == 5.0


def test_distance_metric_stub_names_max_1d_log():
    assert hasattr(DistanceMetricType, "MAX_1D_LOG")
    assert hasattr(DistanceMetricType, "RMSD")
    assert hasattr(DistanceMetricType, "EMD")
    assert not hasattr(DistanceMetricType, "EUCLIDEAN")
    assert not hasattr(DistanceMetricType, "PERIODIC")


def test_set_hyperparameters_kwargs_match_nanobind():
    root = Path(__file__).resolve().parents[2]
    pyi = (root / "python" / "gpr_optim" / "_core.pyi").read_text()
    cpp = (root / "python" / "gpr_optim" / "_core.cpp").read_text()
    assert "update_sqrt_prior" not in pyi
    assert "all_obs" not in pyi
    assert "conf_info" not in pyi
    assert "update_prior: bool = True" in pyi
    assert "observations: Observation" in pyi
    assert '"update_prior"_a' in cpp
    assert '"observations"_a' in cpp
    assert '"atoms_config"_a' in cpp
    gp = gpr_optim.GaussianProcessRegression()
    obs = gpr_optim.Observation()
    cfg = gpr_optim.AtomsConfiguration()
    try:
        gp.set_hyperparameters(obs, cfg, update_prior=False)
    except TypeError as exc:
        pytest.fail(f"documented update_prior keyword rejected: {exc}")
    except Exception:
        pass
    with pytest.raises(TypeError):
        gp.set_hyperparameters(obs, cfg, update_sqrt_prior=False)


def test_set_hyperparameters_stub_matches_nanobind_keywords():
    """Stub kwargs must be the names nanobind accepts."""
    import inspect

    root = Path(__file__).resolve().parents[2]
    pyi = (root / "python" / "gpr_optim" / "_core.pyi").read_text()
    cpp = (root / "python" / "gpr_optim" / "_core.cpp").read_text()
    assert "update_sqrt_prior" not in pyi
    assert "all_obs" not in pyi
    assert "conf_info" not in pyi
    assert "        observations: Observation," in pyi
    assert "        atoms_config: AtomsConfiguration," in pyi
    assert "update_prior: bool = True" in pyi
    assert '"update_prior"_a' in cpp
    assert '"observations"_a, "atoms_config"_a' in cpp
    assert (
        "parameters: dict[str, Any], atoms_config: AtomsConfiguration" in pyi
    )
    assert '"parameters"_a, "atoms_config"_a' in cpp

    hyp = inspect.signature(gpr_optim.GaussianProcessRegression.set_hyperparameters)
    hyp_names = [n for n in hyp.parameters if n != "self"]
    assert hyp_names == [
        "observations",
        "atoms_config",
        "update_sexpat",
        "update_const",
        "update_prior",
    ]
    init = inspect.signature(gpr_optim.GaussianProcessRegression.initialize)
    assert "atoms_config" in init.parameters
    assert "conf_info" not in init.parameters
    opt = inspect.signature(gpr_optim.GaussianProcessRegression.optimize)
    assert "observations" in opt.parameters
    assert "observation" not in opt.parameters


def test_gpneb_config_exposes_verbose_and_model_profile():
    cfg = gpr_optim.GPNEBConfig()
    assert hasattr(cfg, "verbose")
    assert hasattr(cfg, "model_profile")
    assert hasattr(cfg, "seed_full_chain")
    cfg.verbose = False
    cfg.seed_full_chain = True
    cfg.model_profile = GPModelProfile.GPRD_ZBL
    assert cfg.verbose is False
    assert cfg.seed_full_chain is True
    assert cfg.model_profile == GPModelProfile.GPRD_ZBL
