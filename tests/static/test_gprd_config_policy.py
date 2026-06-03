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
    assert "refreshGPRModelFixedThetaIfObjectiveStationary" in dimer_cpp
    assert "getImspeFixedThetaRefreshCalls" in dimer_h


def test_dimer_objective_stationarity_refresh_precedes_full_retrain():
    dimer_cpp = (ROOT / "gpr/AtomicDimer.cpp").read_text()
    start = dimer_cpp.index(
        "std::pair<double, gpr::Coord> AtomicDimer::performGPRIterations"
    )
    body = dimer_cpp[
        start:
        dimer_cpp.index("void AtomicDimer::execute", start)
    ]
    compact = "".join(body.split())

    assert "setHyperparameters(all_obs,atoms_config" in compact
    assert "refreshGPRModelFixedThetaIfObjectiveStationary()" in compact
    assert "optimizeGPRModel()" in compact
    assert (
        compact.index("setHyperparameters(all_obs,atoms_config")
        < compact.index("refreshGPRModelFixedThetaIfObjectiveStationary()")
        < compact.index("optimizeGPRModel()")
    )


def test_dimer_imspe_admission_is_separate_from_retrain_skip():
    dimer_h = (ROOT / "gpr/AtomicDimer.h").read_text()
    dimer_cpp = (ROOT / "gpr/AtomicDimer.cpp").read_text()

    assert "appendObservationIfInformative" in dimer_h
    assert "appendObservationIfInformative" in dimer_cpp
    assert "getImspeAdmittedNearDuplicateObservations" in dimer_h
    assert "computeImspeAdmissionScore" in dimer_cpp
    assert "computeImspeAdmissionScore(R_query, exact_score" in dimer_cpp
    assert "computeImspeAdmissionScore(obs.R, exact_score" in dimer_cpp
    assert "davidson_cap" in dimer_cpp
    assert "next_phase_fixed_theta_refresh_" not in dimer_h


def test_dimer_pre_oracle_imspe_skip_is_opt_in():
    dimer_cpp = (ROOT / "gpr/AtomicDimer.cpp").read_text()
    body = dimer_cpp[
        dimer_cpp.index("bool AtomicDimer::maybeSkipAccurateViaVariance"):
        dimer_cpp.index("bool AtomicDimer::appendObservationIfInformative")
    ]
    compact = "".join(body.split())

    assert "constboolimspe_soft_skip_enabled=" in compact
    assert (
        "if(imspe_soft_skip_enabled&&shouldSkipOracleByImspeAdmission(obs.R))"
        in compact
    )
    assert (
        compact.index("constboolimspe_soft_skip_enabled=")
        < compact.index("shouldSkipOracleByImspeAdmission(obs.R)")
    )


def test_dimer_final_convergence_after_surrogate_skip_requires_true_force():
    dimer_cpp = (ROOT / "gpr/AtomicDimer.cpp").read_text()
    compact = "".join(dimer_cpp.split())

    assert "constboolmidpoint_from_surrogate=maybeSkipAccurateViaVariance" in compact
    assert "if(midpoint_from_surrogate&&final_force_converged)" in compact
    assert "Finalconvergencecertificate:confirmingGP-filled" in compact
    assert "appendConvergenceCertificateObservation" in compact
    assert (
        "constboolcertificate_appended="
        "evaluateAccurateEnergyAndForce(middle_point,potential);" in compact
    )
    assert (
        "if(!final_force_converged&&!certificate_appended)"
        "{appendConvergenceCertificateObservation(middle_point);}" in compact
    )


def test_gprd_cli_replays_gp_options_after_dimer_initialization():
    main_cpp = (ROOT / "main.cpp").read_text()

    assert "void applyGpCliOptions" in main_cpp
    helper = main_cpp[
        main_cpp.index("void applyGpCliOptions"):
        main_cpp.index("// ---------------------------------------------------------------------------\n// main")
    ]
    assert "setHssvdBackend" in helper
    assert "setHssvdDualLapackRrr" in helper
    assert "setDisableOutputNormalization" in helper
    assert "setObjectiveStationaritySkipThreshold" in helper

    con_setup = "setUpProblemFromCon(cli.pos_file, cli.config_file"
    assert con_setup in main_cpp
    assert (
        main_cpp.index("applyGpCliOptions(cli, atomic_dimer);",
                       main_cpp.index(con_setup))
        > main_cpp.index(con_setup)
    )

    legacy_setup = "setUpProblemCuH2(atomic_dimer);"
    assert legacy_setup in main_cpp
    assert (
        main_cpp.index("applyGpCliOptions(cli, atomic_dimer);",
                       main_cpp.index(legacy_setup))
        > main_cpp.index(legacy_setup)
    )


def test_gprd_cli_wires_phase_timing_profile_flag():
    main_cpp = (ROOT / "main.cpp").read_text()

    assert "--report-level" in main_cpp
    assert "report_level" in main_cpp
    assert "parameters.report_level.value = cli.report_level" in main_cpp
    assert "--profile-dimer-times" in main_cpp
    assert "profile_dimer_times" in main_cpp
    assert "dimer.setProfileDimerTimes(true)" in main_cpp
    assert "--profile-energy-split" in main_cpp
    assert "--profile-gradient-split" in main_cpp
    assert "profile_energy_split" in main_cpp
    assert "profile_gradient_split" in main_cpp
    assert "gp->setProfileEnergySplit(true)" in main_cpp
    assert "gp->setProfileGradientSplit(true)" in main_cpp


def test_geometry_objective_wires_energy_phase_split():
    energy_cpp = (ROOT / "gpr/ml/gp/EnergyGradient.cpp").read_text()
    body = energy_cpp[
        energy_cpp.index(
            "double GaussianProcessRegression::evaluateEnergyFromGeometry"
        ):
        energy_cpp.index(
            "void GaussianProcessRegression::evaluateEnergyAndGradientFromGeometry"
        )
    ]

    assert "profile_energy_split_" in body
    assert "Geometry energy phase split" in body
    assert "covariance_assembly=" in body
    assert "cholesky=" in body
    assert "posterior=" in body


def test_gprd_hssvd_auto_keeps_structural_image1_unless_explicit():
    main_cpp = (ROOT / "main.cpp").read_text()

    assert "--eval-image1-each-phase" in main_cpp
    assert "eval_image1_each_phase = -1" in main_cpp
    assert "setEvaluateImage1EachPhase(cli.eval_image1_each_phase != 0)" in main_cpp
    assert "else if (cli.use_hssvd)" in main_cpp
    assert "dimer.setEvaluateImage1EachPhase(true)" in main_cpp


def test_gprd_cli_wires_dimer_imspe_soft_threshold():
    main_cpp = (ROOT / "main.cpp").read_text()

    assert "--dimer-imspe-soft-threshold" in main_cpp
    assert "dimer_imspe_soft_threshold" in main_cpp
    assert "vg.imspe_soft_threshold = cli.dimer_imspe_soft_threshold" in main_cpp
    assert "dimer.setVarianceGateConfig(vg)" in main_cpp


def test_gprd_cli_can_disable_dimer_imspe_history():
    main_cpp = (ROOT / "main.cpp").read_text()

    assert "--dimer-imspe-history-size" in main_cpp
    assert "dimer_imspe_history_size" in main_cpp
    assert "vg.imspe_history_size = std::max(0, cli.dimer_imspe_history_size)" in main_cpp


def test_dimer_imspe_history_has_no_unused_emd_novelty_constant():
    dimer_h = (ROOT / "gpr/AtomicDimer.h").read_text()
    ocineb_h = (ROOT / "gpr/neb/OCINEBController.h").read_text()
    ocineb_cpp = (ROOT / "gpr/neb/OCINEBController.cpp").read_text()
    py_core = (ROOT / "python/gpr_optim/_core.cpp").read_text()

    assert "imspe_emd_novelty_threshold" not in dimer_h
    assert "dimer_imspe_emd_novelty" not in ocineb_h
    assert "dimer_imspe_emd_novelty" not in ocineb_cpp
    assert "dimer_imspe_emd_novelty" not in py_core
    assert "emd_dedup_threshold_" in dimer_h


def test_gprd_cli_wires_dimer_pre_oracle_emd_skip():
    main_cpp = (ROOT / "main.cpp").read_text()

    assert "--dimer-pre-oracle-emd-near-skip" in main_cpp
    assert "dimer_pre_oracle_emd_near_skip" in main_cpp
    assert "vg.pre_oracle_emd_near_skip = cli.dimer_pre_oracle_emd_near_skip" in main_cpp


def test_dimer_pre_oracle_emd_skip_is_midpoint_only_and_certified():
    dimer_h = (ROOT / "gpr/AtomicDimer.h").read_text()
    dimer_cpp = (ROOT / "gpr/AtomicDimer.cpp").read_text()
    compact_h = "".join(dimer_h.split())
    compact_cpp = "".join(dimer_cpp.split())

    assert "pre_oracle_emd_near_skip=false;" in compact_h
    assert "shouldSkipMidpointOracleByEmdNear" in compact_h
    assert (
        "constboolemd_near_midpoint_skip_enabled="
        "role==DimerOracleProbeRole::Midpoint&&"
        "variance_gate_.pre_oracle_emd_near_skip;" in compact_cpp
    )
    assert (
        "if(emd_near_midpoint_skip_enabled&&"
        "shouldSkipMidpointOracleByEmdNear(obs.R))"
        "{calculateApproximatePotential(obs);returntrue;}" in compact_cpp
    )
    assert "if(midpoint_from_surrogate&&final_force_converged)" in compact_cpp


def test_dimer_imspe_soft_skip_is_structural_only():
    dimer_h = (ROOT / "gpr/AtomicDimer.h").read_text()
    dimer_cpp = (ROOT / "gpr/AtomicDimer.cpp").read_text()
    compact_h = "".join(dimer_h.split())
    compact_cpp = "".join(dimer_cpp.split())

    assert "enumclassDimerOracleProbeRole" in compact_h
    assert "StructuralImage1" in compact_h
    assert (
        "constboolallow_imspe_soft_skip="
        "role==DimerOracleProbeRole::StructuralImage1;" in compact_cpp
    )
    assert (
        "maybeSkipAccurateViaVariance(image1,DimerOracleProbeRole::"
        "StructuralImage1)" in compact_cpp
    )
    assert "maybeSkipAccurateViaVariance(middle_point);" in compact_cpp


def test_dimer_structural_image1_oracles_after_unappended_midpoint():
    dimer_cpp = (ROOT / "gpr/AtomicDimer.cpp").read_text()
    compact_cpp = "".join(dimer_cpp.split())

    assert (
        "boolmidpoint_appended=false;"
        "constboolmidpoint_from_surrogate=maybeSkipAccurateViaVariance"
        "(middle_point);" in compact_cpp
    )
    assert (
        "midpoint_appended=evaluateAccurateEnergyAndForce"
        "(middle_point,potential);" in compact_cpp
    )
    assert (
        "constboolmust_oracle_structural_image1=!midpoint_appended;" in compact_cpp
    )
    assert (
        "if(must_oracle_structural_image1||!maybeSkipAccurateViaVariance"
        "(image1,DimerOracleProbeRole::StructuralImage1))" in compact_cpp
    )


def test_dimer_checks_final_midpoint_before_structural_image1():
    dimer_cpp = (ROOT / "gpr/AtomicDimer.cpp").read_text()
    body = dimer_cpp[
        dimer_cpp.index("std::pair<double, gpr::Coord> AtomicDimer::performGPRIterations"):
        dimer_cpp.index("void AtomicDimer::execute")
    ]
    compact = "".join(body.split())

    assert "boolfinal_force_converged=" in compact
    assert "ifevaluate_image1_each_phase_" not in compact
    assert (
        compact.index("boolfinal_force_converged=")
        < compact.index("if(evaluate_image1_each_phase_||")
    )
    assert (
        compact.index("if(final_force_converged)")
        < compact.index("constboolmust_oracle_structural_image1=")
    )


def test_dimer_degenerate_midpoints_trigger_structural_image1_probe():
    dimer_h = (ROOT / "gpr/AtomicDimer.h").read_text()
    dimer_cpp = (ROOT / "gpr/AtomicDimer.cpp").read_text()
    compact_h = "".join(dimer_h.split())
    compact_cpp = "".join(dimer_cpp.split())

    assert "shouldProbeImage1ForDegenerateMidpoint" in compact_h
    assert (
        "consecutive_degenerate_probes_>=kMaxConsecutiveDegenerateProbes"
        in compact_h
    )
    assert (
        "constbooldegenerate_midpoint_probe="
        "shouldProbeImage1ForDegenerateMidpoint();" in compact_cpp
    )
    assert (
        "evaluate_image1_each_phase_||rotation_uninformative||"
        "degenerate_midpoint_probe" in compact_cpp
    )
    assert "consecutive_degenerate_probes_=0;returntrue;" in compact_cpp


def test_dimer_uninformative_rotation_uses_curvature_sign_not_epsilon():
    dimer_h = (ROOT / "gpr/AtomicDimer.h").read_text()
    dimer_cpp = (ROOT / "gpr/AtomicDimer.cpp").read_text()
    compact_h = "".join(dimer_h.split())
    compact_cpp = "".join(dimer_cpp.split())

    assert "kRotationCurvatureEps" not in compact_h
    assert "isRotationCurvatureInformative" in compact_h
    assert (
        "returnstd::isfinite(curvature)&&curvature<0.0;" in compact_cpp
    )
    assert (
        "constboolrotation_uninformative=alignment_abort_tol_>0.0&&"
        "!isRotationCurvatureInformative(curvature);" in compact_cpp
    )


def test_dimer_emd_dedup_uses_stencil_scale_not_literal_fraction():
    dimer_h = (ROOT / "gpr/AtomicDimer.h").read_text()
    dimer_cpp = (ROOT / "gpr/AtomicDimer.cpp").read_text()
    dimer_init_cpp = (ROOT / "gpr/AtomicDimerInit.cpp").read_text()
    compact_h = "".join(dimer_h.split())
    compact_cpp = "".join(dimer_cpp.split())
    compact_init = "".join(dimer_init_cpp.split())

    assert "kEmdDedupFraction" not in compact_h
    assert "kEmdDedupFloor" not in compact_h
    assert "exactEmdDuplicateThreshold" in compact_h
    assert (
        "emd_dedup_threshold_=std::isfinite(dimer_sep)&&dimer_sep>0.0"
        "?dimer_sep:std::sqrt(std::numeric_limits<double>::epsilon());"
        in compact_init
    )
    assert "min_emd<=exactEmdDuplicateThreshold(R_query)" in compact_cpp
    assert "min_emd<=exactEmdDuplicateThreshold(obs.R)" in compact_cpp


def test_hssvd_minimum_mode_bypasses_only_when_dimer_equation_converged():
    dimer_h = (ROOT / "gpr/AtomicDimer.h").read_text()
    dimer_cpp = (ROOT / "gpr/AtomicDimer.cpp").read_text()
    body = dimer_cpp[
        dimer_cpp.index("double AtomicDimer::performRotationAndTranslationPure"):
        dimer_cpp.index("gpr::Coord AtomicDimer::lowestModeFromGradientJacobian")
    ]
    compact = "".join(body.split())
    compact_h = "".join(dimer_h.split())

    assert "isApproximateRotationalConvergenceReached(" in compact_h
    assert "boolhssvd_minimum_mode_ready=false;" in compact
    assert "boolhssvd_rotation_converged=false;" in compact
    assert "hssvd_minimum_mode_ready=true;" in compact
    assert (
        "hssvd_rotation_converged=isApproximateRotationalConvergenceReached("
        "orient,approx_obs,"
        "stop_citeria_gpr.angle_rotation);" in compact
    )
    assert "hssvd_angle_converged" not in compact
    assert "orient_before_hssvd" not in compact
    assert "if(!(hssvd_minimum_mode_ready&&hssvd_rotation_converged)){" in compact
    assert (
        compact.index("hssvd_minimum_mode_ready=true;")
        < compact.index("if(!(hssvd_minimum_mode_ready&&hssvd_rotation_converged)){")
    )
    assert (
        '"SkippediterativedimerrotationbecauseHS-SVDminimum"'
        '"modesatisfiesangletolerance.\\n";' in compact
    )


def test_hssvd_mode_install_predicts_image1_without_recomputing_midpoint():
    dimer_cpp = (ROOT / "gpr/AtomicDimer.cpp").read_text()
    body = dimer_cpp[
        dimer_cpp.index("double AtomicDimer::performRotationAndTranslationPure"):
        dimer_cpp.index("gpr::Coord AtomicDimer::lowestModeFromGradientJacobian")
    ]
    compact = "".join(body.split())

    assert "reuse_existing_approx" not in compact
    assert "stencil_tol" not in compact
    assert "calculateApproximatePotential(image1_only);" in body
    assert "approx_obs.G.row(1)=image1_only.G.row(0);" in compact
    assert "approx_obs.E(0,1)=image1_only.E(0,0);" in compact


def test_gp_hyperparameter_setup_uses_descriptor_scales_not_range_divisors():
    gp_cpp = (ROOT / "gpr/ml/GaussianProcessRegression.cpp").read_text()
    body = gp_cpp[
        gp_cpp.index("void GaussianProcessRegression::setHyperparameters"):
        gp_cpp.index("GaussianProcessRegression::LaplacePosteriorStamp")
    ]
    compact = "".join(body.split())

    assert "range_x/3." not in compact
    assert "range_y/3." not in compact
    assert "distance.dist_at(all_obs.R,all_obs.R" not in compact
    assert "constboolneeds_output_statistics=" in compact
    assert "constboolneeds_prior_scale_update=" in compact
    assert "if(!needs_output_statistics&&!needs_prior_scale_update&&" not in compact
    assert "return;" not in compact
    assert "target_variance" in body
    assert (
        "if(needs_prior_scale_update&&std::isfinite(seed_length_scale_)&&"
        "seed_length_scale_>0.0)" in compact
    )
    assert "prior_parameters.setS2(seed_length_scale_*seed_length_scale_)" in compact


def test_descriptor_prior_scale_has_sympy_derivation():
    script = (ROOT / "scripts/derive_gp_descriptor_prior_scale.py").read_text()

    assert 'dependencies = ["sympy>=1.13"]' in script
    assert "phi_i, phi_j, mu_phi, s_phi, ell, lam" in script
    assert "raw_exponent = ((phi_i - phi_j) / ell) ** 2" in script
    assert "scaled_exponent = ((z_i - z_j) / lam) ** 2" in script
    assert "ell: s_phi * lam" in script


def test_dimer_rotation_certificate_has_sympy_derivation():
    script = (ROOT / "scripts/derive_dimer_rotation_certificate.py").read_text()

    assert 'dependencies = ["sympy>=1.13"]' in script
    assert "10.1063/1.480097" in script
    assert "omega = sp.atan(ratio) / 2" in script
    assert "threshold = sp.solve(sp.Eq(ratio, u), f_rot)[0]" in script


def test_hssvd_dual_lapack_rrr_flag_is_wired_to_gprd_and_gprn():
    main_cpp = (ROOT / "main.cpp").read_text()
    main_neb_cpp = (ROOT / "main_neb.cpp").read_text()
    gp_h = (ROOT / "gpr/ml/GaussianProcessRegression.h").read_text()
    gpneb_h = (ROOT / "gpr/neb/GPNEB.h").read_text()
    gpneb_cpp = (ROOT / "gpr/neb/GPNEB.cpp").read_text()

    assert "--gp-hssvd-dual-lapack-rrr" in main_cpp
    assert "--gp-hssvd-dual-lapack-rrr" in main_neb_cpp
    assert "--gp-hssvd-objective-contractions" in main_cpp
    assert "--gp-hssvd-objective-contractions" in main_neb_cpp
    assert "setHssvdObjectiveContractions" in gp_h
    assert "use_hssvd_objective_contractions" in gpneb_h
    assert (
        "setHssvdObjectiveContractions("
        "config.use_hssvd_objective_contractions)"
        in gpneb_cpp
    )
    assert "setHssvdDualLapackRrr" in gp_h
    assert "hssvd_dual_lapack_rrr" in gpneb_h
    assert "setHssvdDualLapackRrr(config.hssvd_dual_lapack_rrr)" in gpneb_cpp
    assert "--gp-hssvd-local-active-set-size" in main_cpp
    assert "--gp-hssvd-local-active-set-size" in main_neb_cpp
    assert "--gp-hssvd-local-posterior-active-set-size" in main_cpp
    assert "--gp-hssvd-local-posterior-active-set-size" in main_neb_cpp
    assert "setHssvdLocalActiveSetSize" in gp_h
    assert "setHssvdLocalPosteriorActiveSetSize" in gp_h
    assert "hssvd_local_active_set_size" in gpneb_h
    assert "hssvd_local_posterior_active_set_size" in gpneb_h
    assert (
        "setHssvdLocalActiveSetSize(config.hssvd_local_active_set_size)"
        in gpneb_cpp
    )
    assert (
        "setHssvdLocalPosteriorActiveSetSize("
        "config.hssvd_local_posterior_active_set_size)"
        in gpneb_cpp
    )
