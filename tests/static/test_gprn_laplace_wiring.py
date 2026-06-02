from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]


def _read(path: str) -> str:
    return (ROOT / path).read_text()


def _between(text: str, start: str, end: str) -> str:
    return text.split(start, 1)[1].split(end, 1)[0]


def test_gprn_cli_accepts_layered_laplace_flags():
    main_neb = _read("main_neb.cpp")

    for flag in [
        "--uncertainty-mode",
        "--hyperparameter-mode",
        "--use-psis-laplace",
        "--use-psis-deterministic",
        "--use-delta-method",
        "--rff-features",
        "--scalapack-block-size",
        "--scalapack-nprow",
    ]:
        assert flag in main_neb

    uncertainty_parser = _between(
        main_neb,
        "gpr::UncertaintyMode parseUncertaintyMode",
        "gpr::HyperparameterOptimizationMode parseHyperparameterMode",
    )
    assert '"laplace"' in uncertainty_parser
    assert '"laplace-slice"' in uncertainty_parser
    assert '"laplace_slice"' in uncertainty_parser
    assert "gpr::UncertaintyMode::LAPLACE_SLICE" in uncertainty_parser


def test_gprd_and_gprn_cli_accept_map_lbfgs_hyperparameter_mode():
    main_dimer = _read("main.cpp")
    main_neb = _read("main_neb.cpp")

    dimer_block = _between(
        main_dimer,
        "void applyHyperparameterMode",
        "void applyGpCliOptions",
    )
    neb_block = _between(
        main_neb,
        "gpr::HyperparameterOptimizationMode parseHyperparameterMode",
        "gpr::UncertaintyMode parseAcqUncertaintyMode",
    )

    for block in [dimer_block, neb_block]:
        assert '"map_lbfgs"' in block
        assert "gpr::HyperparameterOptimizationMode::MAP_LBFGS" in block


def test_gprn_cli_forwards_laplace_flags_to_gpneb_config():
    main_neb = _read("main_neb.cpp")
    config_block = _between(
        main_neb,
        "gpr::neb::GPNEBConfig config;",
        "// Build the GP-setup callback",
    )

    assert "config.uncertainty_mode = parseUncertaintyMode" in config_block
    assert "config.use_psis_laplace = cli.use_psis_laplace" in config_block
    assert (
        "config.use_psis_deterministic = cli.use_psis_deterministic"
        in config_block
    )
    assert "config.use_delta_method = cli.use_delta_method" in config_block
    assert "config.rff_features = cli.rff_features" in config_block
    assert "config.scalapack_block_size = cli.scalapack_block_size" in config_block
    assert "config.scalapack_nprow = cli.scalapack_nprow" in config_block
    assert re.search(
        r"config\.hyperparameter_mode\s*=\s*"
        r"parseHyperparameterMode\(cli\.hyperparameter_mode\)",
        config_block,
    )


def test_gprn_cli_forwards_objective_stationarity_skip_to_gpneb_config():
    main_neb = _read("main_neb.cpp")
    config_block = _between(
        main_neb,
        "gpr::neb::GPNEBConfig config;",
        "// Build the GP-setup callback",
    )

    assert "--theta-shift-skip-tol" in main_neb
    assert "theta_shift_skip_tol" in main_neb
    assert (
        "config.theta_shift_skip_tol = cli.theta_shift_skip_tol"
        in config_block
    )


def test_gprn_gp_setup_restamps_scg_curvature_default():
    main_neb = _read("main_neb.cpp")
    gp_setup_block = _between(
        main_neb,
        "makeGpSetup(const char* reactant_path",
        "// ---- HDF5 writer",
    )

    assert 'params.curvature_mode.value = "exact"' in gp_setup_block


def test_gpneb_config_exposes_gprd_layered_chain_knobs():
    gpneb_h = _read("gpr/neb/GPNEB.h")

    for field in [
        "gpr::UncertaintyMode uncertainty_mode",
        "bool use_psis_laplace",
        "bool use_psis_deterministic",
        "bool use_delta_method",
        "int rff_features",
        "int scalapack_block_size",
        "int scalapack_nprow",
        "gpr::HyperparameterOptimizationMode hyperparameter_mode",
        "double theta_shift_skip_tol",
    ]:
        assert field in gpneb_h


def test_gpneb_applies_laplace_config_to_internal_gp():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    apply_block = _between(
        gpneb_cpp,
        "void applyConfigToGP",
        "// Global L-BFGS band step",
    )
    apply_flat = " ".join(apply_block.split())

    assert "gp.setHyperparameterOptimizationMode" in apply_block
    assert "gp.setUncertaintyMode(config.uncertainty_mode)" in apply_block
    assert "gpr::UncertaintyMode::LAPLACE_SLICE" in apply_block
    assert "gp.setUsePsisLaplace(config.use_psis_laplace)" in apply_block
    assert (
        "gp.setUsePsisDeterministicGrid(config.use_psis_deterministic)"
        in apply_block
    )
    assert "gp.setUseDeltaMethod(config.use_delta_method)" in apply_block
    assert "gp.setRFFFeaturesRequested(config.rff_features)" in apply_block
    assert "gp.setScalapackBlockSize(config.scalapack_block_size)" in apply_block
    assert "gp.setScalapackNprow(config.scalapack_nprow)" in apply_block
    assert (
        "gp.setObjectiveStationaritySkipThreshold( "
        "config.theta_shift_skip_tol)" in apply_flat
    )


def test_gpneb_objective_stationarity_skip_is_bound_in_python():
    bindings = _read("python/gpr_optim/_core.cpp")

    assert '"theta_shift_skip_tol"' in bindings
    assert "GPNEBConfig::theta_shift_skip_tol" in bindings


def test_gpneb_scalapack_controls_are_bound_in_python():
    bindings = _read("python/gpr_optim/_core.cpp")

    assert '"scalapack_block_size"' in bindings
    assert "GPNEBConfig::scalapack_block_size" in bindings
    assert '"scalapack_nprow"' in bindings
    assert "GPNEBConfig::scalapack_nprow" in bindings


def test_gpneb_gpoie_uses_dispatched_mean_and_variance_paths():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    session_h = _read("gpr/neb/Session.h")

    assert gpneb_cpp.count("applyConfigToGP(config, gp)") >= 2
    assert "calculatePotentialDispatched(" in gpneb_cpp
    assert "calculateVarianceDispatched(" in gpneb_cpp
    assert "void predictAtImage" in session_h
    assert "void varianceAtImage" in session_h
    assert "model.gp().calculatePotentialDispatched(probe)" in session_h
    assert "model.gp().calculateVarianceDispatched(probe)" in session_h


def test_integration_smoke_exercises_laplace_slice_psis_delta_and_rff():
    smoke = _read("tests/integration/test_gprn_smoke.py")

    assert "test_gprn_lj_chain_gp_aie_laplace_slice_psis_delta" in smoke
    assert "test_gprn_lj_chain_gp_aie_rff" in smoke
    assert '"--uncertainty-mode", "laplace-slice"' in smoke
    assert '"--use-psis-laplace", "true"' in smoke
    assert '"--use-delta-method", "true"' in smoke
    assert '"--rff-features", "256"' in smoke
