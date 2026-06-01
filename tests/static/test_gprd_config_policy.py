from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_binary_gprd_config_requires_capnp_build_guard():
    main_cpp = (ROOT / "main.cpp").read_text()

    assert "hasBinaryConfigExtension" in main_cpp
    assert "#ifndef USE_CAPNP" in main_cpp
    assert "requires building with -Duse_capnp=true" in main_cpp
    assert "setUpProblemFromCon(cli.pos_file, cli.config_file" in main_cpp


def test_gprd_cli_wires_objective_stationarity_skip_not_imspe_refit():
    main_cpp = (ROOT / "main.cpp").read_text()
    dimer_h = (ROOT / "gpr/AtomicDimer.h").read_text()
    dimer_cpp = (ROOT / "gpr/AtomicDimer.cpp").read_text()

    assert "--theta-shift-skip-tol" in main_cpp
    assert "theta_shift_skip_tol" in main_cpp
    assert "setObjectiveStationaritySkipThreshold" in main_cpp
    assert "imspe_refit_skip_relative_tol" not in dimer_h
    assert "vg.imspe_refit_skip_relative_tol" not in main_cpp
    assert "refreshGPRModelFixedTheta" in dimer_cpp
    assert "getImspeFixedThetaRefreshCalls" in dimer_h


def test_dimer_imspe_admission_is_separate_from_retrain_skip():
    dimer_h = (ROOT / "gpr/AtomicDimer.h").read_text()
    dimer_cpp = (ROOT / "gpr/AtomicDimer.cpp").read_text()

    assert "appendObservationIfInformative" in dimer_h
    assert "appendObservationIfInformative" in dimer_cpp
    assert "getImspeAdmittedNearDuplicateObservations" in dimer_h
    assert "computeImspeAdmissionScore" in dimer_cpp
    assert "davidson_cap" in dimer_cpp
    assert "next_phase_fixed_theta_refresh_" not in dimer_h
