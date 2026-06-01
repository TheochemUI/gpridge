import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def _read(path: str) -> str:
    return (ROOT / path).read_text()


def _between(text: str, start: str, end: str) -> str:
    return text.split(start, 1)[1].split(end, 1)[0]


def _has_default(text: str, ctype: str, field: str, value: str) -> bool:
    return (
        re.search(rf"\b{ctype}\s+{field}\s*=\s*{re.escape(value)}\s*;", text)
        is not None
    )


def test_ocineb_defaults_are_consistent_between_config_and_cli():
    header = _read("gpr/neb/OCINEBController.h")
    main_neb = _read("main_neb.cpp")

    expected = [
        ("long", "max_steps", "mmf_max_steps", "1000"),
        ("long", "ci_stability_count", "mmf_ci_stability", "5"),
        ("double", "angle_tol", "mmf_angle_tol", "0.85"),
        ("int", "dimer_max_phases", "mmf_max_phases", "1000"),
        ("int", "dimer_max_rot_iter", "mmf_max_rot_iter", "10"),
        ("bool", "dimer_eval_image1", "mmf_eval_image1", "true"),
    ]
    for ctype, config_field, cli_field, value in expected:
        assert _has_default(header, ctype, config_field, value)
        assert _has_default(main_neb, ctype, cli_field, value)


def test_ocineb_dimer_parameters_keep_tight_active_distance():
    controller = _read("gpr/neb/OCINEBController.cpp")
    build_params = _between(
        controller,
        "gpr::InputParameters buildDimerParameters",
        "bool isRank0",
    )

    assert "parameters.actdist_fro.value = 1.0;" in build_params
    assert "parameters.actdist_fro.value = 30.3;" not in build_params
    assert (
        "parameters.eval_image1.value = oci_config.dimer_eval_image1 ? 1 : 0;"
        in build_params
    )


def test_ocineb_molecular_burst_uses_configured_gp_rotations():
    header = _read("gpr/neb/OCINEBController.h")
    controller = _read("gpr/neb/OCINEBController.cpp")
    build_params = _between(
        controller,
        "gpr::InputParameters buildDimerParameters",
        "bool isRank0",
    )

    assert _has_default(header, "int", "dimer_max_rot_iter", "10")
    assert (
        "parameters.num_iter_rot_gp.value = oci_config.dimer_max_rot_iter;"
        in build_params
    )
    assert "parameters.num_iter_rot_gp.value = 10;" not in build_params


def test_ocineb_dimer_gp_attachment_uses_scoped_model_lease():
    controller = _read("gpr/neb/OCINEBController.cpp")
    run_block = _between(
        controller,
        "MMFRunResult OCINEBController::run",
        "OCINEBResult runOCINEB",
    )

    assert "scopedParameterRestore()" in run_block
    assert "gpr::GaussianProcessRegression* attach_gp" not in run_block
    assert "gpr::Observation* attach_init_obs" not in run_block
    assert "theta_snapshot" not in run_block
    assert "recordMaterialized" not in run_block


def test_ocineb_recovery_acceptance_uses_neb_force_objective():
    controller = _read("gpr/neb/OCINEBController.cpp")
    run_block = _between(
        controller,
        "MMFRunResult OCINEBController::run",
        "OCINEBResult runOCINEB",
    )

    assert "const double pre_neb_force" in run_block
    assert "const double recovery_neb_force" in run_block
    assert "shouldAcceptMmfRecovery(\n            pre_neb_force, recovery_neb_force" in run_block
    assert "shouldAcceptMmfRecovery(\n            pre_force, best_force" not in run_block


def test_ocineb_rejected_bursts_do_not_commit_dimer_observations():
    controller = _read("gpr/neb/OCINEBController.cpp")
    run_block = _between(
        controller,
        "MMFRunResult OCINEBController::run",
        "OCINEBResult runOCINEB",
    )

    assert "std::vector<StagedDimerObservation> staged_dimer_observations" in run_block
    assert "bool commit_burst_observations = false;" in run_block
    assert "commit_burst_observations = true;" in run_block
    assert "if (commit_burst_observations) {" in run_block
    assert "session.refreshCovarianceCache();" in run_block


def test_active_learning_session_hides_factor_owner_behind_leases():
    session_h = _read("gpr/neb/Session.h")
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")

    assert "active_singleton_owner" not in session_h
    assert "session->active_singleton_owner" not in gpneb_cpp
    assert "active_model_owner_" in session_h
    assert re.search(r"private:\s+int active_model_owner_", session_h)
    assert "session->refitGP(" in gpneb_cpp


def test_scoped_parameter_restore_destructor_is_noexcept():
    session_h = _read("gpr/neb/Session.h")

    assert "~ScopedParameterRestore() noexcept(false)" not in session_h
    assert "~ScopedParameterRestore() noexcept" in session_h


def test_training_geometry_objective_is_lexically_scoped():
    header = _read("gpr/ml/GaussianProcessRegression.h")
    optimize_cpp = _read("gpr/ml/gp/Optimize.cpp")
    energy_gradient_cpp = _read("gpr/ml/gp/EnergyGradient.cpp")

    assert "TrainingGeometryGuard" not in header
    assert "current_training_kernel_geometry_" not in header
    assert "evaluateEnergyAndGradientViaActiveGeometry" not in header
    assert "evaluateEnergyAndGradientViaActiveGeometry" not in energy_gradient_cpp
    assert "TrainingGeometryObjective" in optimize_cpp
    assert "TrainingGeometryObjective geometry_objective" in optimize_cpp
    assert re.search(
        r"&TrainingGeometryObjective::\s*evaluateEnergyAndGradient", optimize_cpp
    )
    assert "evaluateDirectionalCurvature" in _between(
        optimize_cpp, "struct TrainingGeometryObjective", "}  // namespace"
    )


def test_gpneb_does_not_pre_gate_ocineb_hook_on_legacy_force_threshold():
    gpneb_h = _read("gpr/neb/GPNEB.h")
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    hook_block = _between(
        gpneb_cpp,
        "Per-outer-iter hook",
        "if (hook_converged) {",
    )

    assert "mmf_force_threshold" not in gpneb_h
    assert "mmf_force_threshold" not in hook_block
    assert "mmf_gate" not in hook_block
    assert "config.outer_iter_hook && session && ci_active" in hook_block


def test_ocineb_hook_uses_climbing_neb_force_for_trigger():
    controller = _read("gpr/neb/OCINEBController.cpp")
    hook_block = _between(
        controller,
        "neb_cfg_with_hook.outer_iter_hook",
        "auto burst =",
    )

    assert "path.computeNEBForces();" in hook_block
    assert "path.nebForce(ci_image_idx).norm()" in hook_block
    assert "path.image(ci_image_idx).gradient.norm()" not in hook_block


def test_gp_oie_ci_activation_uses_true_relaxed_band_force():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    activation_block = _between(
        gpneb_cpp,
        "Phase 1 -> Phase 2 (CI activation)",
        "Acquisition. worst_idx is",
    )

    # The climbing image activates on the latest TRUE oracle force, not
    # the GP-predicted force -- the GP-min trap drives the GP force
    # spuriously low while the true force is still large.
    assert "shouldActivateClimbingImage(" in activation_block
    assert "f0_baseline, ci_candidate_variance)) {" in activation_block
    assert "f0_baseline, max_chain_var" not in activation_block

    activation_predicate = _between(
        gpneb_cpp,
        "bool shouldActivateClimbingImage(",
        "bool shouldFlagGpMinTrap",
    )
    # Adaptive threshold: a fraction of the initial-path baseline F0,
    # never a static absolute tolerance. Variance can request an oracle
    # at the CI candidate but does not block CI activation.
    assert "config.ci_activation_factor" in activation_predicate
    assert (
        "true_force < config.ci_activation_factor * f0"
        in activation_predicate
    )
    assert "(void)ci_candidate_variance;" in activation_predicate
    assert "posteriorVarianceConverged(ci_candidate_variance" not in activation_predicate


def test_gp_oie_refit_refreshes_unevaluated_images_before_force_gate():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    post_refit_block = _between(
        gpneb_cpp,
        "Drop high-gradient training points before retraining.",
        "Convergence check (Acq. 2: variance + force)",
    )

    assert "session->refitGP(reinit_hyperparams);" in post_refit_block
    assert "session->refreshCovarianceCache();" in post_refit_block
    assert "gp.optimize(training_obs);" in post_refit_block
    assert "gp.updateModelWithFullData(training_obs);" in post_refit_block
    assert "refreshGpPath(/*preserve_evaluated=*/true)" in post_refit_block
    assert post_refit_block.index("session->refitGP(reinit_hyperparams);") < (
        post_refit_block.index("refreshGpPath(/*preserve_evaluated=*/true)")
    )
    assert post_refit_block.index("session->refreshCovarianceCache();") < (
        post_refit_block.index("refreshGpPath(/*preserve_evaluated=*/true)")
    )
    assert post_refit_block.index("gp.optimize(training_obs);") < (
        post_refit_block.index("refreshGpPath(/*preserve_evaluated=*/true)")
    )
    assert post_refit_block.index("gp.updateModelWithFullData(training_obs);") < (
        post_refit_block.index("refreshGpPath(/*preserve_evaluated=*/true)")
    )


def test_gp_oie_imspe_refit_skip_is_relative_and_cli_visible():
    gpneb_h = _read("gpr/neb/GPNEB.h")
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    main_neb = _read("main_neb.cpp")

    assert _has_default(
        gpneb_h, "double", "imspe_refit_skip_relative_tol", "0.0"
    )
    assert "--imspe-refit-skip-relative-tol" in main_neb
    assert "imspeRelativeGain" in gpneb_cpp
    assert "selected_score / chain_trace" in gpneb_cpp
    assert "shouldUseFixedThetaRefreshFromImspe" in gpneb_cpp


def test_gp_oie_gp_prediction_refresh_clears_oracle_evaluated_flag():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    refresh_block = _between(
        gpneb_cpp,
        "auto refreshGpPath = [&](bool preserve_evaluated)",
        "auto refreshAllGpPath = [&]()",
    )

    assert "path.image(i).evaluated = false;" in refresh_block


def test_gp_oie_phase1_relaxation_restarts_from_initial_or_latest_equal_band():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    setup_block = _between(
        gpneb_cpp,
        "auto snapshotPathPositions = [&]()",
        "for (int outer = 0; outer < config.max_outer_iter; ++outer)",
    )
    outer_prefix = _between(
        gpneb_cpp,
        "for (int outer = 0; outer < config.max_outer_iter; ++outer)",
        "Arc-length reparametrization",
    )
    inner_exit_block = _between(
        gpneb_cpp,
        "for (; inner < configured_inner_limit; ++inner)",
        "Pick worst image",
    )

    assert "initial_relaxation_positions" in setup_block
    assert "latest_equal_positions" in setup_block
    assert "latest_climb_positions" in setup_block
    assert "ci_active && have_latest_climb_positions" in outer_prefix
    assert "ci_active && have_latest_equal_positions" in outer_prefix
    assert "outer >= config.phase1_min_iter" in outer_prefix
    assert "restorePathPositions(use_latest_equal" in outer_prefix
    assert "latest_equal_positions = snapshotPathPositions();" in inner_exit_block
    assert "have_latest_equal_positions = true;" in inner_exit_block
    assert "latest_climb_positions = snapshotPathPositions();" in inner_exit_block
    assert "have_latest_climb_positions = true;" in inner_exit_block


def test_gp_oie_band_force_convergence_does_not_drive_ci_activation():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    convergence_block = _between(
        gpneb_cpp,
        "Convergence check (Acq. 2: variance + force)",
        "result.max_force_history.push_back",
    )
    activation_force_block = _between(
        gpneb_cpp,
        "result.max_force_history.push_back",
        "result.outer_iterations = outer + 1;",
    )

    assert "max_oracle_force" in convergence_block
    assert "path.nebForce(worst_idx).norm()" in convergence_block
    assert "last_true_force = oracle_target_force" in activation_force_block
    compact_activation = re.sub(r"\s+", "", activation_force_block)
    assert (
        "updateInitialForceBaseline(f0_baseline,oracle_target_force,ci_active)"
        in compact_activation
    )
    assert "std::max(f0_baseline, oracle_target_force)" not in activation_force_block
    assert "last_true_force = max_oracle_force" not in activation_force_block


def test_gp_oie_variance_gate_uses_energy_variance_channel():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    variance_block = _between(
        gpneb_cpp,
        "auto probeChainVariance =",
        "detail::NEBBandObjective band_objective",
    )

    assert "observationEnergyVariance" in variance_block
    assert "observationEnergyGradientVariance" not in variance_block
    assert "if (gp_min_trap_fallback_needed" not in gpneb_cpp
    assert "applyOracleFallbackStep(" not in gpneb_cpp


def test_gp_oie_inner_relaxation_certifies_gradient_variance():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    inner_block = _between(
        gpneb_cpp,
        "Inner GP relaxation",
        "Pick worst image",
    )
    acquisition_block = _between(
        gpneb_cpp,
        "Compute per-image GP posterior variance",
        "Phase 1 -> Phase 2",
    )

    assert "auto probeChainGradientVariance" in inner_block
    assert "proposal_variance_probe =\n                    probeChainGradientVariance" in inner_block
    assert "auto probeChainEnergyVariance" in inner_block
    assert "variance_probe = probeChainEnergyVariance" in acquisition_block


def test_gp_oie_inner_control_certifies_trust_without_outer_clip():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    inner_block = _between(
        gpneb_cpp,
        "Inner GP relaxation",
        "Pick worst image",
    )
    proposal_helper = _between(
        gpneb_cpp,
        "bool acceptTrustCertifiedProposal",
        "double maxBandMotion",
    )

    assert "rejectUntrustedStep" not in inner_block
    assert "unc_inner_abort" not in inner_block
    assert "probeChainVariance" in inner_block
    assert "proposalTrustCertified" in inner_block
    assert "acceptTrustCertifiedProposal" in inner_block
    assert "posteriorVarianceExceedsTolerance" not in proposal_helper
    assert "(void)trust_at_current;" not in proposal_helper
    assert "trust_at_current()" in proposal_helper
    assert "clipImageToOuterTrust" in gpneb_cpp
    assert "Outer trust clip" not in gpneb_cpp
    assert "outer_trust_clip_idx" not in gpneb_cpp


def test_gp_oie_has_no_cartesian_training_hull_gate():
    sources = [
        "gpr/neb/GPNEB.cpp",
        "gpr/neb/GPNEB.h",
        "gpr/capi/gpr_optim_c.cpp",
        "gpr/capi/gpr_optim_c.h",
        "main_neb.cpp",
        "python/gpr_optim/_core.cpp",
        "python/gpr_optim/neb/_driver.py",
    ]

    for relpath in sources:
        contents = _read(relpath)
        assert "band_hull_radius" not in contents
        assert "training-hull" not in contents
        assert "Training-hull" not in contents


def test_gp_oie_inner_variance_probe_scores_trust_rejected_proposal():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    inner_block = _between(
        gpneb_cpp,
        "Inner GP relaxation",
        "Pick worst image",
    )

    assert "const auto current_variance" not in inner_block
    assert inner_block.index(
        "const Eigen::VectorXd accepted_positions"
    ) < inner_block.index("band_optimizer.step")
    assert inner_block.index("band_optimizer.step") < inner_block.index(
        "const auto proposal_variance_probe"
    )
    assert "auto proposalVariance" not in inner_block
    assert "acceptTrustCertifiedProposal(" in inner_block
    assert "band_optimizer.reset();" in inner_block
    assert "pre_inner_variance_exceeded" not in inner_block


def test_gp_oie_inner_relaxation_is_not_preempted_by_variance_gate():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    inner_block = _between(
        gpneb_cpp,
        "Inner GP relaxation",
        "Pick worst image",
    )

    assert "allInteriorImagesObserved(path, training_obs)" not in inner_block
    assert "observed_chain_inner_limit" not in inner_block
    assert "pre_inner_variance_probe" not in inner_block
    assert "for (; inner < configured_inner_limit; ++inner)" in inner_block


def test_gp_oie_map_uses_posterior_variance_for_acquisition():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    variance_block = _between(
        gpneb_cpp,
        "Compute per-image GP posterior variance",
        "Phase 1 -> Phase 2",
    )
    acquisition_block = _between(
        gpneb_cpp,
        "Acquisition. worst_idx is",
        "OIE: one image evaluated",
    )
    convergence_block = _between(
        gpneb_cpp,
        "Convergence check",
        "Per-outer-iter hook",
    )

    assert "uncertainty_mode != gpr::UncertaintyMode::MAP" not in gpneb_cpp
    assert "config.uncertainty_mode == gpr::UncertaintyMode::MAP" not in convergence_block
    assert "probeChainEnergyVariance(&per_image_var)" in variance_block
    assert "variance_exceeded" in acquisition_block
    assert re.search(r"if\s*\(\s*variance_exceeded", acquisition_block)


def test_gp_oie_acquisition_prefers_unobserved_positions():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    acquisition_scoring_block = _between(
        gpneb_cpp,
        "Phase 1 acquisition dispatch",
        "Phase 1 -> Phase 2",
    )

    assert "acquisition_score" in acquisition_scoring_block
    assert "acquisition_eligible" in acquisition_scoring_block
    assert "selectUnobservedAcquisitionIndex" in acquisition_scoring_block
    assert "training_obs" in acquisition_scoring_block


def test_gp_oie_rejected_proposal_becomes_acquisition_target():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    inner_block = _between(
        gpneb_cpp,
        "Inner GP relaxation",
        "Pick worst image",
    )
    acquisition_block = _between(
        gpneb_cpp,
        "Acquisition. worst_idx is",
        "OIE: one image evaluated",
    )
    evaluation_block = _between(
        gpneb_cpp,
        "OIE: one image evaluated",
        "Phase 2 secondary oracle",
    )
    convergence_block = _between(
        gpneb_cpp,
        "Convergence check",
        "Per-outer-iter hook",
    )

    assert "rejected_proposal_acquisition" in inner_block
    assert "rejected_certification_positions" in inner_block
    assert "selectRejectedProposalAcquisitionTarget" in inner_block
    assert "band_objective.setPositions(accepted_positions);" in inner_block
    assert inner_block.index(
        "selectRejectedProposalAcquisitionTarget"
    ) < inner_block.index("band_objective.setPositions(accepted_positions);")
    assert "if (rejected_proposal_acquisition)" in acquisition_block
    assert "!variance_exceeded && rejected_proposal_acquisition" not in acquisition_block
    assert "rejected_proposal_acquisition" in acquisition_block
    assert "oracle_positions" in evaluation_block
    assert "oracle_updates_current_path" in evaluation_block
    assert "if (oracle_updates_current_path)" in evaluation_block
    assert "oracle_updates_current_path &&" in convergence_block


def test_gp_oie_variance_gate_does_not_abs_negative_variance():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")

    assert "sanitizePosteriorVariance" in gpneb_cpp
    assert "std::abs(probe.E(0, 0))" not in gpneb_cpp


def test_gp_oie_uses_full_optimizer_inner_relaxation_budget():
    gpneb_h = _read("gpr/neb/GPNEB.h")
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    gprn = _read("main_neb.cpp")
    inner_block = _between(
        gpneb_cpp,
        "Inner GP relaxation",
        "Pick worst image",
    )

    assert "int max_inner_iter_gp = 10000" in gpneb_h
    assert "neb_max_inner_iter" in gprn
    assert "--neb-max-inner-iter" in gprn
    assert "config.max_inner_iter_gp = cli.neb_max_inner_iter;" in gprn
    assert "double gp_tol_divisor = 3.0" in gpneb_h
    assert "oieGpInnerTolerance(config, smallest_oracle_force)" in inner_block
    assert "effective_inner_conv_tol" in inner_block


def test_gp_oie_lbfgs_controls_are_publicly_wired():
    gpneb_h = _read("gpr/neb/GPNEB.h")
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    gprn = _read("main_neb.cpp")
    bindings = _read("python/gpr_optim/_core.cpp")
    driver = _read("python/gpr_optim/neb/_driver.py")

    for name in (
        "lbfgs_max_move",
        "lbfgs_memory",
        "lbfgs_inverse_curvature",
        "lbfgs_finite_difference",
        "lbfgs_auto_scale",
        "lbfgs_angle_reset",
        "lbfgs_distance_reset",
    ):
        assert f"GPNEBConfig::{name}" in bindings
        assert f"config.{name}" in gpneb_cpp
        assert f"cfg.{name}" in driver
        assert name in gpneb_h

    for flag in (
        "--neb-lbfgs-max-move",
        "--neb-lbfgs-memory",
        "--neb-lbfgs-inverse-curvature",
        "--neb-lbfgs-finite-difference",
        "--neb-lbfgs-auto-scale",
        "--neb-lbfgs-angle-reset",
        "--neb-lbfgs-distance-reset",
    ):
        assert flag in gprn


def test_gp_oie_reparam_controls_are_publicly_wired():
    gpneb_h = _read("gpr/neb/GPNEB.h")
    gprn = _read("main_neb.cpp")
    bindings = _read("python/gpr_optim/_core.cpp")
    driver = _read("python/gpr_optim/neb/_driver.py")
    capi_h = _read("gpr/capi/gpr_optim_c.h")
    capi_cpp = _read("gpr/capi/gpr_optim_c.cpp")

    for name in ("reparam_period", "reparam_tol"):
        assert f"GPNEBConfig::{name}" in bindings
        assert f"cfg.{name}" in driver
        assert name in gpneb_h
        assert name in capi_h
        assert f"neb_cfg.{name}" in capi_cpp

    assert "--neb-reparam-period" in gprn
    assert "--neb-reparam-tol" in gprn


def test_gp_oie_local_gp_uses_geometric_neighborhood_samples():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    eligible_block = _between(
        gpneb_cpp,
        "auto localEligible = [&](int i)",
        "auto makeProbe = [&](int i)",
    )

    # A per-image local GP is eligible when the image's geometric
    # neighbourhood has enough distinct active-learning rows. Requiring
    # repeated direct rows for the same image index keeps local GPs off
    # during the exploratory sweep and routes the tiny Baker systems back
    # through the global surrogate.
    assert "imageModelEligibleForPrediction(i)" in eligible_block
    session_h = _read("gpr/neb/Session.h")
    eligibility_block = _between(
        session_h,
        "[[nodiscard]] bool imageModelEligibleForPrediction(int i) const",
        "/// Per-image predict with global fallback",
    )
    assert ".hasEnoughRows(min_per_image_n_train)" in eligibility_block
    assert ".hasEnoughDirectRows(min_per_image_n_train)" not in eligibility_block


def test_gp_oie_chain_prediction_uses_local_models_without_global_pool():
    gpneb_cpp = _read("gpr/neb/GPNEB.cpp")
    refresh_block = _between(
        gpneb_cpp,
        "auto refreshGpPath = [&](bool preserve_evaluated)",
        "auto probeChainVariance = [&](std::vector<double>* per_image_var)",
    )
    variance_block = _between(
        gpneb_cpp,
        "auto probeChainVariance =",
        "detail::NEBBandObjective band_objective",
    )

    assert "std::vector<char> global_required" in refresh_block
    assert "computeGlobalPotentials(global_required, global_potential)" in refresh_block
    assert "precisionPoolEnergyGradient" not in refresh_block
    assert "predictAt(i, single_pt)" not in refresh_block
    assert "std::vector<char> global_required" in variance_block
    assert "computeGlobalVariances(global_required, global_variance," in variance_block
    assert "precisionPoolVariance" not in variance_block
    assert "varianceAt(i, probe)" not in variance_block


def test_gprn_summary_and_exit_use_global_mpi_state():
    main_neb = _read("main_neb.cpp")

    rank_setup = main_neb.index("int writer_rank = 0;")
    rank_guard = main_neb.index("if (writer_rank == 0) {", rank_setup)
    summary = main_neb.index('std::cout << "Oracle calls (to convergence): "')
    hdf5 = main_neb.index("#ifdef WITH_HDF5", summary)

    assert rank_setup < rank_guard < summary < hdf5
    assert 'std::cout << "Converged: "' in main_neb[rank_guard:hdf5]
    assert "return overall_converged ? 0 : 2;" in main_neb
    assert "return result.converged ? 0 : 2;" not in main_neb
