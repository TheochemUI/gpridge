// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <cstdlib>

#include "drivers/gprn/Gprn.h"

namespace gprn::driver {

bool validOracleSessionPathCheckpoint(
    const gpr::neb::NEBOracleSessionCheckpoint& checkpoint)
{
    return checkpoint.positions.rows() >= 2 &&
           checkpoint.positions.cols() > 0 && checkpoint.positions.allFinite();
}

bool installOracleSessionPathCheckpoint(
    gpr::neb::GPNEBConfig& config,
    const gpr::neb::NEBOracleSessionCheckpoint& checkpoint)
{
    if (!validOracleSessionPathCheckpoint(checkpoint)) return false;
    config.initial_path = checkpoint.positions;
    config.has_initial_path = true;
    config.oracle_transition_focal_image = checkpoint.focal_image_index;
    return true;
}

// ---- main -----------------------------------------------------------

// Called only from the readcon branch of main, so it shares that guard.
// Copy the parsed command line onto the NEB configuration. This is the bulk
// of main(): 127 lines of field-for-field assignment, sentinel-guarded
// overrides and the moving-atom union of the two endpoints.
void applyCliToNebConfig(const CliArgs& cli, const LoadedFrame& reactant,
                         const LoadedFrame& product,
                         gpr::neb::GPNEBConfig& config)
{
    config.max_outer_iter = cli.max_iterations;
    config.outer_budget_per_image = cli.gp_outer_budget_per_image;
    config.variance_spread_factor = cli.gp_variance_spread_factor;
    config.band_refinement_max = cli.band_refinements;
    config.band_certificate_force_scale = cli.band_certificate_force_scale;
    config.first_attempt_wall_seconds = cli.first_attempt_wall_seconds;
    config.attach_manifold_chart = cli.gp_manifold_chart;
    config.spring_constant = cli.spring_constant;
    config.spring_constant_min = cli.spring_constant_min;
    config.max_inner_iter_gp = cli.neb_max_inner_iter;
    config.oie_fixed_point_measured_step = cli.oie_fixed_point_measured_step;
    config.oie_fixed_point_reparam = cli.oie_fixed_point_reparam;
    config.oie_hook_reparam = cli.oie_hook_reparam;
    config.lbfgs_max_move = cli.lbfgs_max_move;
    config.ci_index_certificate = cli.ci_index_certificate;
    // Asking for the stencil file is asking for the certificate.
    config.force_stop_certificate =
        cli.force_stop_certificate || cli.oracle_stencil_output != nullptr;
    {
        gpr::optim::VibrationalStencil mode =
            gpr::optim::VibrationalStencil::Full;
        if (!gpr::optim::parseVibrationalStencil(cli.vibrational_stencil, mode))
            throw std::invalid_argument(
                "--vibrational-stencil requires full, vibrational, or lanczos");
        config.vibrational_stencil = mode;
    }
    config.band_midpoint_certificate = cli.band_midpoint_certificate;
    config.hold_refined_spacing = cli.hold_refined_spacing;
    config.band_leak_bound = cli.band_leak_bound;
    config.lbfgs_memory = cli.lbfgs_memory;
    config.gp_local_fraction = cli.gp_local_fraction;
    config.gp_local_radius = cli.gp_local_radius;
    config.gp_local_window = cli.gp_local_window;
    config.gp_local_trust = cli.gp_local_trust;
    config.gp_local_inner_max = cli.gp_local_inner_max;
    config.gp_local_refit_iters = cli.gp_local_refit_iters;
    config.gp_local_sweep = cli.gp_local_sweep;
    config.gp_local_refit_every = cli.gp_local_refit_every;
    config.gp_local_noise = cli.gp_local_noise;
    config.gp_local_pair_cutoff = cli.gp_local_pair_cutoff;
    config.gp_local_pair_spacing = cli.gp_local_pair_spacing;
    config.gp_local_cycles = cli.gp_local_cycles;
    config.gp_local_pair_split = cli.gp_local_pair_split;
    config.gp_local_pair_tail_refresh = cli.gp_local_pair_tail_refresh;
    config.gp_local_far_trust = cli.gp_local_far_trust;
    config.gp_local_residual = cli.gp_local_residual;
    config.gp_local_keep_memory = cli.gp_local_keep_memory;
    config.gp_local_phase = cli.gp_local_phase;
    config.gp_local_safeguard = cli.gp_local_safeguard;
    config.gp_local_grow_radius = cli.gp_local_grow_radius;
    config.gp_local_jacobi = cli.gp_local_jacobi;
    config.gp_local_batch = cli.gp_local_batch;
    config.gp_local_batch_growth = cli.gp_local_batch_growth;
    config.gp_local_batch_max = cli.gp_local_batch_max;
    config.gp_local_sweep_images = cli.gp_local_sweep_images;
    config.gp_local_initial_sweep = cli.gp_local_initial_sweep;
    config.gp_local_inner_tol_factor = cli.gp_local_inner_tol;
    config.gp_local_far_refresh = cli.gp_local_far_refresh;
    if (!gpr::neb::GPNEBConfig::parseBandEngineKind(cli.band_engine,
                                                    config.band_engine)) {
        std::cerr
            << "unknown --neb-band-engine: " << cli.band_engine
            << R"( (internal-lbfgs|rg-lbfgs|rg-fire|rg-saddle|rg-saddle-rtr|rg-saddle-ode12r|rg-saddle-ode12r-exp))"
            << '\n';
        std::exit(1);
    }
    config.lbfgs_inverse_curvature = cli.lbfgs_inverse_curvature;
    config.lbfgs_finite_difference = cli.lbfgs_finite_difference;
    config.lbfgs_auto_scale = cli.lbfgs_auto_scale;
    config.lbfgs_angle_reset = cli.lbfgs_angle_reset;
    config.lbfgs_distance_reset = cli.lbfgs_distance_reset;
    config.lbfgs_sketch_history = cli.lbfgs_sketch_history;
    config.lbfgs_sketch_seed = cli.lbfgs_sketch_seed;
    config.lbfgs_sketch_h0_rank = cli.lbfgs_sketch_h0_rank;
    config.lbfgs_sketch_h0_eps = cli.lbfgs_sketch_h0_eps;
    config.lbfgs_newton_agreement = cli.lbfgs_newton_agreement;
    config.reparam_period = cli.reparam_period;
    config.reparam_tol = cli.reparam_tol;
    config.eon_inner_mode = cli.eon_inner_mode;
    config.climbing_image = cli.climbing_image;
    config.climbing_image_converged_only = cli.climbing_image_converged_only;
    config.kernel_support_freezes_band = cli.kernel_support_freezes_band;
    config.ci_activation_tol = cli.ci_activation_tol;
    config.ci_activation_factor = cli.ci_activation_factor;
    config.use_idpp = cli.use_idpp;
    config.use_sidpp = cli.use_sidpp;
    config.sidpp_alpha = cli.sidpp_alpha;
    config.sidpp_geodesic = cli.sidpp_geodesic;
    config.geodesic_retraction = cli.geodesic_retraction;
    config.use_relative_neighborhood_graph =
        cli.use_relative_neighborhood_graph;
    config.use_geodesic_image_prior = cli.use_geodesic_image_prior;
    config.use_geometric_spring = cli.use_geometric_spring;
    config.uncertainty_aware_projection = cli.uncertainty_aware_projection;
    config.acquisition = cli.acquisition;
    config.use_three_phase_picker = cli.use_three_phase_picker;
    config.imspe_refit_skip_relative_tol = cli.imspe_refit_skip_relative_tol;
    config.seed_full_chain = cli.seed_full_chain;
    if (cli.secant_hessian_method == "bfgs")
        config.secant_hessian.method = gpr::optim::SecantHessianMethod::BFGS;
    else if (cli.secant_hessian_method == "sr1")
        config.secant_hessian.method = gpr::optim::SecantHessianMethod::SR1;
    else if (cli.secant_hessian_method == "bofill")
        config.secant_hessian.method = gpr::optim::SecantHessianMethod::Bofill;
    else
        throw std::invalid_argument(
            "--secant-hessian-method requires bfgs, sr1, or bofill");
    if (!std::isfinite(cli.secant_consistency_tolerance) ||
        cli.secant_consistency_tolerance < 0.0)
        throw std::invalid_argument(
            "--secant-consistency-tolerance must be finite and nonnegative");
    if (!std::isfinite(cli.secant_fd_step) || !(cli.secant_fd_step > 0.0))
        throw std::invalid_argument(
            "--secant-fd-step must be finite and positive");
    config.secant_hessian.consistency_check = cli.secant_hessian_consistency;
    config.secant_hessian.quadratic_prior_mean = cli.secant_quadratic_mean;
    config.secant_hessian.seed_curvature = cli.secant_seed_curvature;
    config.secant_hessian.consistency_relative_tolerance =
        cli.secant_consistency_tolerance;
    config.secant_hessian.finite_difference_step = cli.secant_fd_step;
    config.evals_per_iter = cli.evals_per_iter;
    config.record_band_trace = cli.gp_trace || cli.trace_band_history;
    config.record_band_trace_snapshot = cli.trace_band_history;
    config.record_band_trace_geometry =
        cli.trace_band_history && cli.trace_con_output != nullptr;
    config.seed = cli.seed;
    config.n_atoms = static_cast<int>(reactant.atomic_numbers.size());
    config.atomic_numbers = reactant.atomic_numbers;
    if (reactant.has_cell && !cli.gp_nonperiodic) {
        config.cell = gpr::geometry::micLattice(reactant.box);
    } else {
        config.cell.fill(0.0);
    }
    config.remove_molecular_rigid_motion =
        cli.remove_molecular_rigid_motion && config.n_atoms >= 2 &&
        !reactant.any_fixed && !product.any_fixed &&
        !gpr::geometry::cellIsMicLattice(config.cell.data());
    config.moving_atoms.assign(reactant.moving_atoms.size(), 1);
    for (std::size_t i = 0; i < config.moving_atoms.size(); ++i) {
        const bool reactant_moves =
            i < reactant.moving_atoms.size() && reactant.moving_atoms[i];
        const bool product_moves =
            i < product.moving_atoms.size() && product.moving_atoms[i];
        config.moving_atoms[i] = (reactant_moves || product_moves) ? 1 : 0;
    }

    // Layered-chain knobs (mirror gprd's main.cpp block at lines
    // 387-441). All forwarded onto the freshly built GP inside
    // gpr::neb::gpNEB's GP-OIE branch via applyConfigToGP.
    config.uncertainty_mode = parseUncertaintyMode(cli.uncertainty_mode);
    if (cli.variance_convention == "latent") {
        config.variance_convention =
            gpr::GaussianProcessRegression::VarianceConvention::Latent;
    } else if (cli.variance_convention == "predictive") {
        config.variance_convention =
            gpr::GaussianProcessRegression::VarianceConvention::Predictive;
    } else {
        rejectFlagValue("--gp-variance-convention", cli.variance_convention);
    }
    // Sentinel-guarded overrides: each flag defaults to "keep the
    // GPNEBConfig engine default" so the CLI surface is complete
    // without duplicating the defaults here.
    if (cli.unc_convergence >= 0.0)
        config.unc_convergence = cli.unc_convergence;
    config.restricted_variance_acquisition =
        cli.restricted_variance_acquisition;
    if (cli.ucb_kappa >= 0.0) config.ucb_kappa = cli.ucb_kappa;
    if (cli.use_triplet >= 0) config.use_triplet = cli.use_triplet != 0;
    if (cli.dimer_use_global_gp >= 0)
        config.dimer_use_global_gp = cli.dimer_use_global_gp != 0;
    if (cli.dimer_analytic_curvature >= 0)
        config.dimer_analytic_curvature = cli.dimer_analytic_curvature != 0;
    if (cli.hutch_num_probes >= 0)
        config.hutch_num_probes = cli.hutch_num_probes;
    if (cli.inner_conv_tol >= 0.0) config.inner_conv_tol = cli.inner_conv_tol;
    if (cli.gp_tol_divisor >= 0.0) config.gp_tol_divisor = cli.gp_tol_divisor;
    if (cli.num_bigiter_initparam >= 0)
        config.num_bigiter_initparam = cli.num_bigiter_initparam;
    config.use_psis_laplace = cli.use_psis_laplace;
    config.use_psis_deterministic = cli.use_psis_deterministic;
    config.use_delta_method = cli.use_delta_method;
    config.rff_features = cli.rff_features;
    if (config.rff_features < -1) {
        std::cerr << "--rff-features must be a non-negative integer or auto\n";
        std::exit(1);
    }
    config.rff_force_tol_fraction = cli.rff_force_tol_fraction;
    if (!std::isfinite(config.rff_force_tol_fraction) ||
        config.rff_force_tol_fraction < 0.0 ||
        config.rff_force_tol_fraction >= 1.0) {
        std::cerr << "--rff-force-tol-fraction must be in [0, 1)\n";
        std::exit(1);
    }
    config.local_tier_classic = cli.gp_local_tier;
    config.use_hssvd_solver = cli.use_hssvd_solver;
    config.use_hssvd_objective_contractions =
        cli.use_hssvd_objective_contractions;
    config.hssvd_dual_chop_tol = cli.hssvd_dual_chop_tol;
    config.hssvd_dual_randomized_sketch = cli.hssvd_dual_randomized_sketch;
    config.hssvd_dual_lapack_rrr = cli.hssvd_dual_lapack_rrr;
    config.hssvd_local_active_set_size = cli.hssvd_local_active_set_size;
    config.hssvd_local_posterior_active_set_size =
        cli.hssvd_local_posterior_active_set_size;
    config.per_image_min_train = cli.per_image_min_train;
    config.per_image_knn = cli.per_image_knn;
    config.disable_output_normalization = cli.disable_output_norm;
    config.output_scale_floor = cli.output_scale_floor;
    config.use_zbl_prior_mean = cli.use_zbl_prior_mean;
    config.use_rigid_null_deflation = cli.use_rigid_null_deflation;
    config.use_ff_prior_mean = cli.use_ff_prior_mean;
    config.prior_mean_potential = cli.gp_prior_mean_potential;
    config.stable_posterior_variance = cli.stable_posterior_variance;
    config.learn_likelihood_noise = cli.gp_learn_noise;
    config.robust_nu = cli.gp_robust_nu;
    config.fit_step_stop = cli.gp_fit_step_stop;
    config.use_virtual_observations = cli.gp_virtual_obs;
    config.virtual_obs_noise = cli.gp_virtual_obs_noise;
    config.use_drift_budget = cli.gp_drift_budget;
    config.channel_survey = cli.gp_channel_survey;
    config.use_geodesic_prior = cli.gp_geodesic_prior;
    config.use_chem_factorized_hyper = cli.gp_chem_hyper;
    config.use_adaptive_prune = cli.gp_adaptive_prune;
    config.adaptive_prune_growth = cli.gp_adaptive_prune_growth;
    config.adaptive_prune_max_observations = cli.gp_adaptive_prune_max;
    config.use_resolution_dedup = cli.gp_resolution_dedup;
    config.refit_training_revisions = cli.gp_refit_cadence;
    config.model_profile = parseModelProfile(cli.model_profile);
    config.active_posterior_refits = cli.gp_active_posterior ||
                                     cli.gp_environment_residuals ||
                                     cli.gp_metric_kernel != "off";
    config.environment_residuals = cli.gp_environment_residuals;
    (void)gpr::GaussianProcessRegression::
        environmentResidualDescriptorFromName(
            cli.gp_environment_residual_descriptor);
    config.environment_residual_descriptor =
        cli.gp_environment_residual_descriptor;
    (void)gpr::GaussianProcessRegression::metricKernelChartFromName(
        cli.gp_metric_kernel);
    config.metric_kernel = cli.gp_metric_kernel;
    config.metric_kernel_only = cli.gp_metric_kernel_only;
    config.atomic_environments = cli.gp_atomic_environments;
    config.additive_pair_residuals = cli.gp_additive_pair_residuals;
    if (cli.gp_prior_mean_statistic == "max") {
        config.prior_mean_statistic = gpr::PriorMeanStatistic::Maximum;
    } else if (cli.gp_prior_mean_statistic != "mean") {
        throw std::invalid_argument(
            "--gp-prior-mean-statistic expects mean or max");
    }
    const gpr::PairCutoff validate_cutoff(cli.gp_pair_cutoff,
                                          cli.gp_pair_cutoff_width);
    config.pair_cutoff = cli.gp_pair_cutoff;
    config.pair_cutoff_width = cli.gp_pair_cutoff_width;
    config.scalapack_block_size = cli.scalapack_block_size;
    config.scalapack_nprow = cli.scalapack_nprow;
    config.theta_shift_skip_tol = cli.theta_shift_skip_tol;
    config.theta_shift_skip_auto = cli.theta_shift_skip_auto;
    config.gp_fps_history = cli.gp_fps_history;
    config.gp_anneal_stage = cli.gp_anneal_stage;
    config.gp_anneal_budget = cli.gp_anneal_budget;
    config.gp_anneal_replicas = cli.gp_anneal_replicas;
    config.gp_anneal_every = cli.gp_anneal_every;
    config.gp_variance_subset = cli.gp_variance_subset;
    config.ci_stencil_step = cli.ci_stencil_step;
    // A requested certificate makes this band the final stage. Without a
    // request nothing is measured at the force stop, so no hand-off exists.
    config.saddle_stage_follows = false;
    // Classic profiles default to SCG while retaining an explicit solver
    // choice for their joint NLML objective. Every other profile, with the
    // flag omitted, uses rgmin L-BFGS. INLA's exact Hessian does not return
    // inside the campaign wall on the larger cells.
    bool hyperparameter_mode_chosen = false;
    if (cli.hyperparameter_mode == nullptr &&
        !gpr::usesClassicJointEnergyForcePrior(config.model_profile)) {
        config.hyperparameter_mode =
            gpr::HyperparameterOptimizationMode::RGMIN_OPT;
        config.rgmin_method = RGMIN_LBFGS;
        config.rgmin_method_set = true;
        hyperparameter_mode_chosen = true;
    }
    if (!hyperparameter_mode_chosen) {
        // Classic profiles keep SCG when the flag is omitted. A named
        // mode is parsed from the flag. parseHyperparameterMode(nullptr)
        // still returns INLA, and this branch does not call it.
        if (cli.hyperparameter_mode == nullptr) {
            config.hyperparameter_mode =
                gpr::HyperparameterOptimizationMode::SCG;
        } else {
            config.hyperparameter_mode =
                parseHyperparameterMode(cli.hyperparameter_mode);
        }
    }
    if (cli.hyperparameter_mode != nullptr &&
        std::strncmp(cli.hyperparameter_mode, "rgmin:", 6) == 0) {
        rgmin_method_t m{};
        if (!funcmin::RgminOpt::methodFromName(cli.hyperparameter_mode + 6,
                                               m)) {
            throw std::runtime_error(
                std::string("unknown rgmin method in --hyperparameter-mode: ") +
                (cli.hyperparameter_mode + 6));
        }
        config.rgmin_method = m;
        config.rgmin_method_set = true;
    }
    config.hyperparameter_objective =
        parseHyperparameterObjectiveMode(cli.hyperparameter_objective);
    config.hyperparameter_objective_explicit =
        cli.hyperparameter_objective != nullptr;
    config.trust_metric = parseTrustMetric(cli.trust_metric);
    config.use_adaptive_trust = cli.use_adaptive_trust;
    config.rho_trust = cli.rho_trust;
    config.trust_radius = cli.trust_radius;
    config.trust_adaptive_A = cli.trust_adaptive_A;
    config.trust_adaptive_floor = cli.trust_adaptive_floor;
    config.trust_t_min = cli.trust_t_min;
    config.inner_unc_relative = cli.inner_unc_relative;
    config.trust_delta_explore = cli.trust_delta_explore;
    config.trust_half_life = cli.trust_half_life;
    config.trust_ratio_at_limit = cli.trust_ratio_at_limit;
    config.scalefree_trust = cli.scalefree_trust;
    config.scalefree_tau = cli.scalefree_tau;
    config.use_ls_prior = cli.ls_prior;
    config.use_lognormal_magn_prior = cli.lognormal_magn_prior;
    if (cli.gp_population_prior != nullptr && *cli.gp_population_prior != 0)
        config.gp_population_prior = cli.gp_population_prior;
    config.ls_seed_chemical_floor = cli.ls_seed_chemical_floor;
    if (cli.rgsaddle_library != nullptr) {
        config.rgsaddle_library = cli.rgsaddle_library;
    } else if (const char* env = std::getenv("RGSADDLE_LIBRARY");
               env != nullptr && *env != 0) {
        // A non-empty RGSADDLE_LIBRARY is the index-test selection when
        // the flag is omitted. The linked library runs the test.
        config.rgsaddle_library = env;
    }
    // Bofill reads this before its first call. The update is the linked
    // rgsaddle_hessian_bofill.
    gpr::optim::setBofillRgsaddleLibrary(config.rgsaddle_library.c_str());
    config.rgsaddle_refine = cli.rgsaddle_refine;
    config.principled_nugget = cli.principled_nugget;
    config.subset_failure_escalation = cli.subset_failure_escalation;
    config.skip_unchanged_subset_fit = cli.skip_unchanged_subset_fit;
    config.evidence_refit_trigger = cli.evidence_refit_trigger;
    config.kappa_max = cli.kappa_max;
    config.rgmin_initial_log_move = cli.gp_initial_log_move;
    config.rgmin_initial_log_move_whole_session =
        cli.gp_initial_log_move_session;
    config.rgmin_warm_start = cli.gp_map_warm_start;
}

void configureFrozenBandContacts(gpr::neb::GPNEBConfig& config,
                                 const Eigen::VectorXd& full_reactant_positions,
                                 const std::vector<int>& full_atomic_numbers,
                                 const std::vector<int>& moving_file_index)
{
    // An empty index map denotes an unpacked frame with every atom moving.
    config.frozen_positions.resize(0);
    config.frozen_atomic_numbers.clear();
    if (!moving_file_index.empty() &&
        moving_file_index.size() < full_atomic_numbers.size()) {
        std::vector<char> moves(full_atomic_numbers.size(), 0);
        for (int index: moving_file_index)
            moves[static_cast<std::size_t>(index)] = 1;
        const std::size_t n_frozen =
            full_atomic_numbers.size() - moving_file_index.size();
        config.frozen_positions.resize(3 * static_cast<Eigen::Index>(n_frozen));
        Eigen::Index k = 0;
        for (std::size_t i = 0; i < full_atomic_numbers.size(); ++i) {
            if (moves[i]) continue;
            config.frozen_positions.segment<3>(k) =
                full_reactant_positions.segment<3>(
                    3 * static_cast<Eigen::Index>(i));
            config.frozen_atomic_numbers.push_back(full_atomic_numbers[i]);
            k += 3;
        }
    }
}

}  // namespace gprn::driver
