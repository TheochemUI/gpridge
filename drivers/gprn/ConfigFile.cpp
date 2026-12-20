// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <cstdlib>

#include "drivers/gprn/Gprn.h"

namespace gprn::driver {

#ifdef USE_CAPNP
// TOML values populate the CLI baseline. Argum handlers only overwrite fields
// for options present on argv, so flag order does not change precedence.
void applyConfigFileToCliArgs(const gpr::io::UnifiedConfigMessage& msg,
                              CliArgs& a, std::deque<std::string>& strings)
{
    auto params = msg.reader();
    if (params.hasPotentialConfig()) {
        capnp::MallocMessageBuilder oracle;
        oracle.setRoot(params.getPotentialConfig());
        const auto words = capnp::messageToFlatArray(oracle);
        const auto bytes = words.asBytes();
        a.potential_parameters.assign(bytes.begin(), bytes.end());
    }

    gpr::neb::GPNEBConfig neb_cfg;
    gpr::io::applyNebConfigFromCapnp(params, neb_cfg,
                                     /*validate_rigid_deflation=*/false);
    gpr::neb::OCINEBConfig oci_cfg;
    gpr::io::applyOciConfigFromCapnp(params, oci_cfg);
    gpr::io::MetatomicConfigFields meta_cfg;
    gpr::io::applyMetatomicConfigFromCapnp(params, meta_cfg);
    gpr::io::NebDriverConfig driver_cfg;
    gpr::io::applyDriverConfigFromCapnp(params, driver_cfg);

    const auto store = [&](const std::string& value) {
        strings.push_back(value);
        return strings.back().c_str();
    };
    if (!driver_cfg.reactant.empty())
        a.reactant_file = store(driver_cfg.reactant);
    if (!driver_cfg.product.empty()) a.product_file = store(driver_cfg.product);
    if (!meta_cfg.model_path.empty()) a.model_path = store(meta_cfg.model_path);
    a.output = store(driver_cfg.output);
    if (!driver_cfg.con_output.empty())
        a.con_output = store(driver_cfg.con_output);
    if (!driver_cfg.trace_con_output.empty())
        a.trace_con_output = store(driver_cfg.trace_con_output);
    a.gp_initialization = gpr::io::readGpInitializationOverrides(params);

    a.potential = driver_cfg.potential;
    {
        auto oracle = gpr::io::readOracleSelection(params);
        if (!oracle.library_path.empty())
            a.potential_library = oracle.library_path;
        a.potential_params = oracle.params_path;
        a.potential_payload = std::move(oracle.opaque_payload);
        a.plugin_name = oracle.plugin_name;
    }
    a.device = meta_cfg.device;
    a.n_images = driver_cfg.n_images;
    a.seed = driver_cfg.seed;
    a.endpoint_assign = driver_cfg.endpoint_assign;
    a.endpoint_assign_kmax = driver_cfg.endpoint_assign_kmax;
    a.midrun_realign = driver_cfg.midrun_realign;
    a.use_prune = driver_cfg.use_prune;
    a.trace_band_history = driver_cfg.trace_band_history;

    a.metatomic_rotations = meta_cfg.n_symmetry_rotations;
    a.metatomic_so3_probe = meta_cfg.so3_probe_scatter;
    a.metatomic_so3_policy = meta_cfg.so3_policy;
    a.metatomic_uncertainty = meta_cfg.uncertainty_threshold;
    a.irc_saddle_hessian = driver_cfg.irc_saddle_hessian;
    if (!driver_cfg.gp_init.empty()) a.gp_init = driver_cfg.gp_init;
    a.vibrational_stencil = driver_cfg.vibrational_stencil;

    // ---- NEB driver knobs (GPNEBConfig) ----------------------------------
    a.nebmode = configEnumName(neb_cfg.mode);
    a.climbing_image = neb_cfg.climbing_image;
    a.climbing_image_converged_only = neb_cfg.climbing_image_converged_only;
    a.ci_activation_tol = neb_cfg.ci_activation_tol;
    a.ci_activation_factor = neb_cfg.ci_activation_factor;
    a.converged_force = neb_cfg.conv_tol;
    a.convergence_force_norm =
        gpr::forceNormName(neb_cfg.convergence_force_norm);
    a.max_iterations = neb_cfg.max_outer_iter;
    a.spring_constant = neb_cfg.spring_constant;
    a.spring_constant_min = neb_cfg.spring_constant_min;
    a.neb_max_inner_iter = neb_cfg.max_inner_iter_gp;
    a.lbfgs_max_move = neb_cfg.lbfgs_max_move;
    a.lbfgs_memory = neb_cfg.lbfgs_memory;
    a.lbfgs_inverse_curvature = neb_cfg.lbfgs_inverse_curvature;
    a.lbfgs_finite_difference = neb_cfg.lbfgs_finite_difference;
    a.lbfgs_auto_scale = neb_cfg.lbfgs_auto_scale;
    a.lbfgs_angle_reset = neb_cfg.lbfgs_angle_reset;
    a.lbfgs_distance_reset = neb_cfg.lbfgs_distance_reset;
    a.lbfgs_sketch_history = neb_cfg.lbfgs_sketch_history;
    a.lbfgs_sketch_seed = neb_cfg.lbfgs_sketch_seed;
    a.lbfgs_sketch_h0_rank = neb_cfg.lbfgs_sketch_h0_rank;
    a.lbfgs_sketch_h0_eps = neb_cfg.lbfgs_sketch_h0_eps;
    a.lbfgs_newton_agreement = neb_cfg.lbfgs_newton_agreement;
    a.reparam_period = neb_cfg.reparam_period;
    a.reparam_tol = neb_cfg.reparam_tol;
    a.eon_inner_mode = neb_cfg.eon_inner_mode;
    a.use_idpp = neb_cfg.use_idpp;
    a.use_sidpp = neb_cfg.use_sidpp;
    a.sidpp_alpha = neb_cfg.sidpp_alpha;
    a.sidpp_geodesic = neb_cfg.sidpp_geodesic;
    a.use_geodesic_image_prior = neb_cfg.use_geodesic_image_prior;
    a.use_geometric_spring = neb_cfg.use_geometric_spring;
    a.acquisition = neb_cfg.acquisition;
    a.use_three_phase_picker = neb_cfg.use_three_phase_picker;
    a.seed_full_chain = neb_cfg.seed_full_chain;
    a.evals_per_iter = neb_cfg.evals_per_iter;
    a.uncertainty_mode = store(configEnumName(neb_cfg.uncertainty_mode));
    a.use_psis_laplace = neb_cfg.use_psis_laplace;
    a.use_psis_deterministic = neb_cfg.use_psis_deterministic;
    a.use_delta_method = neb_cfg.use_delta_method;
    a.rff_features = neb_cfg.rff_features;
    a.rff_force_tol_fraction = neb_cfg.rff_force_tol_fraction;
    a.stable_posterior_variance = neb_cfg.stable_posterior_variance;
    a.use_hssvd_solver = neb_cfg.use_hssvd_solver;
    a.use_hssvd_objective_contractions =
        neb_cfg.use_hssvd_objective_contractions;
    a.hssvd_dual_chop_tol = neb_cfg.hssvd_dual_chop_tol;
    a.hssvd_dual_randomized_sketch = neb_cfg.hssvd_dual_randomized_sketch;
    a.hssvd_dual_lapack_rrr = neb_cfg.hssvd_dual_lapack_rrr;
    a.hssvd_local_active_set_size = neb_cfg.hssvd_local_active_set_size;
    a.hssvd_local_posterior_active_set_size =
        neb_cfg.hssvd_local_posterior_active_set_size;
    a.per_image_min_train = neb_cfg.per_image_min_train;
    a.per_image_knn = neb_cfg.per_image_knn;
    a.disable_output_norm = neb_cfg.disable_output_normalization;
    a.output_scale_floor = neb_cfg.output_scale_floor;
    a.profile_predict_mean = params.getGpr().getProfilePredictMean();
    a.profile_energy_split = params.getGpr().getProfileEnergySplit();
    a.profile_gradient_split = params.getGpr().getProfileGradientSplit();
    a.use_zbl_prior_mean = neb_cfg.use_zbl_prior_mean;
    a.use_rigid_null_deflation = neb_cfg.use_rigid_null_deflation;
    a.scalapack_block_size = neb_cfg.scalapack_block_size;
    a.scalapack_nprow = neb_cfg.scalapack_nprow;
    a.linalg_mode = neb_cfg.linalg_mode;
    if (driver_cfg.linalg_threads > 0)
        a.linalg_threads = driver_cfg.linalg_threads;
    if (!driver_cfg.training_product_library.empty())
        a.training_product_library = driver_cfg.training_product_library;
    a.theta_shift_skip_tol = neb_cfg.theta_shift_skip_tol;
    a.theta_shift_skip_auto = neb_cfg.theta_shift_skip_auto;
    const auto optimizer = params.getOptimizer();
    if (optimizer.getWorkflowModeExplicit() ||
        optimizer.getWorkflowMode() !=
            gpr::schema::HyperparameterWorkflowMode::INLA) {
        a.hyperparameter_mode =
            store(configEnumName(neb_cfg.hyperparameter_mode));
    }
    if (optimizer.getObjectiveExplicit() ||
        optimizer.getObjective() !=
            gpr::schema::HyperparameterObjective::NLML) {
        a.hyperparameter_objective =
            store(configEnumName(neb_cfg.hyperparameter_objective));
    }
    a.trust_metric = configEnumName(neb_cfg.trust_metric);
    a.use_adaptive_trust = neb_cfg.use_adaptive_trust;
    a.trust_radius = neb_cfg.trust_radius;
    a.trust_adaptive_A = neb_cfg.trust_adaptive_A;
    a.trust_adaptive_floor = neb_cfg.trust_adaptive_floor;
    a.trust_t_min = neb_cfg.trust_t_min;
    a.inner_unc_relative = neb_cfg.inner_unc_relative;
    a.trust_delta_explore = neb_cfg.trust_delta_explore;
    a.trust_half_life = neb_cfg.trust_half_life;
    a.trust_ratio_at_limit = neb_cfg.trust_ratio_at_limit;
    a.scalefree_trust = neb_cfg.scalefree_trust;
    a.scalefree_tau = neb_cfg.scalefree_tau;
    a.ls_prior = neb_cfg.use_ls_prior;
    a.principled_nugget = neb_cfg.principled_nugget;
    a.subset_failure_escalation = neb_cfg.subset_failure_escalation;
    a.gp_initial_log_move = neb_cfg.rgmin_initial_log_move;
    a.gp_initial_log_move_session =
        neb_cfg.rgmin_initial_log_move_whole_session;
    a.gp_map_warm_start = neb_cfg.rgmin_warm_start;
    a.skip_unchanged_subset_fit = neb_cfg.skip_unchanged_subset_fit;
    a.evidence_refit_trigger = neb_cfg.evidence_refit_trigger;
    a.kappa_max = neb_cfg.kappa_max;
    a.imspe_refit_skip_relative_tol = neb_cfg.imspe_refit_skip_relative_tol;

    // ---- OCINEB / MMF (OCINEBConfig) -------------------------------------
    a.use_mmf = oci_cfg.use_mmf;
    a.rg_minmode_dimer = oci_cfg.rg_minmode_dimer;
    a.mmf_trigger_force = oci_cfg.trigger_force;
    a.mmf_trigger_factor = oci_cfg.trigger_factor;
    a.mmf_max_steps = oci_cfg.max_steps;
    a.mmf_angle_tol = oci_cfg.alignment_cos_tol;
    a.mmf_max_phases = oci_cfg.dimer_max_phases;
    a.mmf_max_inner_iter = oci_cfg.dimer_max_inner_iter;
    a.mmf_max_rot_iter = oci_cfg.dimer_max_rot_iter;
    a.mmf_eval_image1 = oci_cfg.dimer_eval_image1;
    a.mmf_perturb = oci_cfg.perturb_along_tangent;
    a.mmf_keep_improving = oci_cfg.keep_force_improving_burst;
    a.mmf_imspe_soft_threshold = oci_cfg.dimer_imspe_soft_threshold;
    if (oci_cfg.dimer_variance_tau_abs > 0.0)
        a.variance_accept_tau = oci_cfg.dimer_variance_tau_abs;
    // A negative or NaN sentinel preserves the controller default.
    if (oci_cfg.dimer_variance_tau_rel >= 0.0)
        a.variance_accept_tau_relative = oci_cfg.dimer_variance_tau_rel;
}

#endif

}  // namespace gprn::driver
