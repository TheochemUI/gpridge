from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_binary_gprd_config_requires_capnp_build_guard():
    main_cpp = (ROOT / "main.cpp").read_text()

    assert "hasBinaryConfigExtension" in main_cpp
    assert "#ifndef USE_CAPNP" in main_cpp
    assert "requires building with -Duse_capnp=true" in main_cpp
    assert "setUpProblemFromCon(cli.pos_file, cli.config_file" in main_cpp


def test_gprd_cli_wires_imspe_fixed_theta_refresh():
    main_cpp = (ROOT / "main.cpp").read_text()
    dimer_h = (ROOT / "gpr/AtomicDimer.h").read_text()
    dimer_cpp = (ROOT / "gpr/AtomicDimer.cpp").read_text()

    assert "--imspe-refit-skip-relative-tol" in main_cpp
    assert "imspe_refit_skip_relative_tol" in main_cpp
    assert "vg.imspe_refit_skip_relative_tol" in main_cpp
    assert "setVarianceGateConfig(vg)" in main_cpp
    assert "double imspe_refit_skip_relative_tol = 0.0;" in dimer_h
    assert "refreshGPRModelFixedTheta" in dimer_cpp
    assert "getImspeFixedThetaRefreshCalls" in dimer_h
