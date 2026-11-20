# SPDX-License-Identifier: MIT
"""Parity checks for Python bindings vs C++ public enums / board helpers.

No PES evaluation. Skips only if the extension module is missing.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import gpr_optim._core  # noqa: E402,F401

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


def test_gpneb_defaults_match_option_catalogue():
    config = gpr_optim.GPNEBConfig()
    assert config.mode == gpr_optim.NEBMode.GP_OIE
    assert config.conv_tol == 0.05
    assert config.model_profile == GPModelProfile.EXTENDED
    assert config.max_outer_iter == 200
    assert config.use_idpp is False
    assert config.use_sidpp is True
    assert config.acquisition == AcquisitionType.TPE
    assert config.use_adaptive_trust is False
    assert config.hssvd_dual_chop_tol == 1e-6
    assert config.hssvd_dual_lapack_rrr is True


def test_paper_preset_is_opt_in_and_changes_no_default():
    from gpr_optim._config import attributes

    library = gpr_optim.GPNEBConfig()
    assert library.conv_tol == 0.05
    assert library.model_profile == GPModelProfile.EXTENDED
    config = gpr_optim.GPNEBConfig()
    gpr_optim.apply_search_preset(config, "paper")
    assert config.conv_tol == 0.0514221
    assert config.model_profile == GPModelProfile.GPRD_ZBL
    before, after = attributes(library), attributes(config)
    assert {name for name in before if after[name] != before[name]} == {
        "conv_tol",
        "model_profile",
    }
    assert gpr_optim.GPNEBConfig().conv_tol == 0.05


def test_search_preset_reports_the_paper_settings():
    paper = gpr_optim.search_preset("paper")
    assert paper == {
        "force_tolerance": 0.0514221,
        "band_model_profile": GPModelProfile.GPRD_ZBL,
    }


def test_unknown_search_preset_names_the_known_ones():
    from gpr_optim.errors import InvalidArgumentError

    message = "unknown preset 'published'; known presets: paper"
    with pytest.raises(InvalidArgumentError, match=message):
        gpr_optim.search_preset("published")
    with pytest.raises(InvalidArgumentError, match=message):
        gpr_optim.apply_search_preset(gpr_optim.GPNEBConfig(), "published")


def test_dimer_gp_defaults_match_option_catalogue():
    from gpr_optim._api import default_gpr_parameters, default_parameters

    for defaults in (default_parameters(), default_gpr_parameters()):
        assert defaults["gp_sigma2"] == 1e-4
        assert defaults["jitter_sigma2"] == 1e-4
        assert defaults["sigma2"] == 1e-4
        assert defaults["max_iter"] == 400
        assert defaults["tolerance_func"] == 1e-3
        assert defaults["tolerance_sol"] == 1e-3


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
    assert cfg.band_refinement_max == 1
    assert cfg.climbing_image_converged_only is True
    assert cfg.band_certificate_force_scale == 0.0
    assert gpr_optim.GPNEBConfig().band_certificate_force_scale == 0.0
    assert cfg.band_midpoint_certificate is False
    assert cfg.ci_index_certificate is False
    assert cfg.band_leak_bound is False
    selected = production_baker_gpneb_config(
        band_midpoint_certificate=True, ci_index_certificate=True, band_leak_bound=True
    )
    assert selected.band_midpoint_certificate is True
    assert selected.ci_index_certificate is True
    assert selected.band_leak_bound is True
    assert cfg.first_attempt_wall_seconds == 180.0
    assert production_baker_nimages() == 8
    hl = production_baker_high_level_kwargs()
    assert hl["acquisition"] == "max_variance"
    assert hl["model_profile"] == "gprd_zbl"
    assert hl["use_mmf"] is False


def _nanobind_param_names(method) -> list[str]:
    """Parameter names from nanobind ``__nb_signature__`` or the first ``__doc__`` line.

    Vendored nanobind 2.10.2 exposes ``__nb_signature__`` and a docstring, not
    ``__text_signature__``. ``inspect.signature`` therefore raises ValueError
    on ``nanobind.nb_method`` before any kwargs assertion can run.
    """
    text = None
    nb_sig = getattr(method, "__nb_signature__", None)
    if nb_sig:
        first = nb_sig[0]
        if isinstance(first, (tuple, list)) and first:
            text = first[0]
        elif isinstance(first, str):
            text = first
    if not text:
        doc = getattr(method, "__doc__", None) or ""
        text = doc.splitlines()[0] if doc else ""
    if not text:
        raise AssertionError(f"no nanobind signature on {method!r}")
    open_paren = text.find("(")
    close_paren = text.rfind(")")
    if open_paren < 0 or close_paren <= open_paren:
        raise AssertionError(f"unparseable nanobind signature: {text!r}")
    names: list[str] = []
    depth = 0
    token: list[str] = []
    for ch in text[open_paren + 1 : close_paren]:
        if ch in "([{":
            depth += 1
            token.append(ch)
        elif ch in ")]}":
            depth = max(depth - 1, 0)
            token.append(ch)
        elif ch == "," and depth == 0:
            names.append("".join(token).strip())
            token = []
        else:
            token.append(ch)
    tail = "".join(token).strip()
    if tail:
        names.append(tail)
    out: list[str] = []
    for part in names:
        if not part or part in {"*", "/"}:
            continue
        ident = part.lstrip("*").split(":", 1)[0].split("=", 1)[0].strip()
        if ident and ident != "self":
            out.append(ident)
    return out


def test_ocineb_config_binds_dest_minmode_dimer():
    cfg = gpr_optim.OCINEBConfig()
    assert cfg.rg_minmode_dimer is False
    cfg.rg_minmode_dimer = True
    assert cfg.rg_minmode_dimer is True


def test_gpneb_config_binds_rgsaddle_library():
    cfg = gpr_optim.GPNEBConfig()
    assert cfg.rgsaddle_library == ""
    cfg.rgsaddle_library = "librgsaddle.so"
    assert cfg.rgsaddle_library == "librgsaddle.so"


def test_rg_minmode_dimer_threaded_in_python_sources():
    root = Path(__file__).resolve().parents[2]
    cpp = (root / "python" / "gpr_optim" / "_core.cpp").read_text()
    pyi = (root / "python" / "gpr_optim" / "_core.pyi").read_text()
    session = (root / "python" / "gpr_optim" / "session.py").read_text()
    driver = (root / "python" / "gpr_optim" / "neb" / "_driver.py").read_text()
    assert "rg_minmode_dimer" in cpp
    assert "&gpr::neb::OCINEBConfig::rg_minmode_dimer" in cpp
    assert "RgMinMode::kOciBurstKind" in cpp
    assert "rg_minmode_dimer: bool" in pyi
    assert "rg_minmode_dimer" in session
    assert "oci_cfg.rg_minmode_dimer" in session
    assert "rg_minmode_dimer" in driver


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
    assert "parameters: dict[str, Any], atoms_config: AtomsConfiguration" in pyi
    assert '"parameters"_a, "atoms_config"_a' in cpp

    hyp_names = _nanobind_param_names(
        gpr_optim.GaussianProcessRegression.set_hyperparameters
    )
    assert hyp_names == [
        "observations",
        "atoms_config",
        "update_sexpat",
        "update_const",
        "update_prior",
    ]
    init_names = _nanobind_param_names(gpr_optim.GaussianProcessRegression.initialize)
    assert "atoms_config" in init_names
    assert "conf_info" not in init_names
    opt_names = _nanobind_param_names(gpr_optim.GaussianProcessRegression.optimize)
    assert "observations" in opt_names
    assert "observation" not in opt_names


def test_nanobind_param_names_reads_nb_signature_not_inspect():
    class FakeNbMethod:
        __nb_signature__ = (
            (
                r"def set_hyperparameters(self, observations, atoms_config, "
                r"update_sexpat: bool = \0, update_const: bool = \1, "
                r"update_prior: bool = \2) -> None",
                None,
                None,
            ),
        )
        __doc__ = "unused first line that must not be parsed"

    assert _nanobind_param_names(FakeNbMethod()) == [
        "observations",
        "atoms_config",
        "update_sexpat",
        "update_const",
        "update_prior",
    ]

    class FakeDocOnly:
        __doc__ = "initialize(self, parameters, atoms_config)\nInitialize the GP model."

    assert _nanobind_param_names(FakeDocOnly()) == [
        "parameters",
        "atoms_config",
    ]


def test_gpneb_config_exposes_verbose_and_model_profile():
    cfg = gpr_optim.GPNEBConfig()
    assert hasattr(cfg, "verbose")
    assert hasattr(cfg, "model_profile")
    assert hasattr(cfg, "seed_full_chain")
    assert hasattr(cfg, "restricted_variance_acquisition")
    assert cfg.restricted_variance_acquisition is False
    assert hasattr(cfg, "use_relative_neighborhood_graph")
    assert cfg.use_relative_neighborhood_graph is False
    cfg.verbose = False
    cfg.seed_full_chain = True
    cfg.model_profile = GPModelProfile.GPRD_ZBL
    assert cfg.verbose is False
    assert cfg.seed_full_chain is True
    assert cfg.model_profile == GPModelProfile.GPRD_ZBL
