// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

#include "drivers/gprd/Gprd.h"

namespace gprd::driver {
namespace {

std::string joinFields(const std::vector<std::string>& values)
{
    std::string out;
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) out += ",";
        out += values[i];
    }
    return out;
}

}  // namespace

std::vector<std::string> cliArgLines(const CliArgs& a)
{
    auto bstr = [](bool value) {
        return std::string(value ? "true" : "false");
    };
    auto dstr = [](double value) {
        std::ostringstream out;
        out << std::setprecision(17) << value;
        return out.str();
    };
    auto join = [](const std::vector<std::string>& values) {
        return joinFields(values);
    };
    std::vector<std::string> lines;
    lines.reserve(160);
    auto add = [&](const std::string& key, const std::string& value) {
        lines.push_back(key + "=" + value);
    };

    add("pos_file", a.pos_file);
    add("preset", a.preset);
    add("oracle_stencil_output", a.oracle_stencil_output);
    add("oracle_stencil_step", dstr(a.oracle_stencil_step));
    add("oracle_stencil_noise", dstr(a.oracle_stencil_noise));
    add("vibrational_stencil", a.vibrational_stencil);
    add("vibrational_stencil_set", bstr(a.vibrational_stencil_set));
    add("weak_mode_continuations", std::to_string(a.weak_mode_continuations));
    add("config_file", a.config_file);
    add("gp_environment_types", a.gp_environment_types);
    add("gp_active_posterior", bstr(a.gp_active_posterior));
    add("gp_environment_residuals", bstr(a.gp_environment_residuals));
    add("gp_metric_kernel", a.gp_metric_kernel);
    add("gp_metric_kernel_only", bstr(a.gp_metric_kernel_only));
    add("gp_atomic_environments", bstr(a.gp_atomic_environments));
    add("gp_additive_pair_residuals", bstr(a.gp_additive_pair_residuals));
    add("gp_ls_seed_chemical_floor", bstr(a.gp_ls_seed_chemical_floor));
    add("gp_prior_mean_statistic", a.gp_prior_mean_statistic);
    add("gp_pair_cutoff", dstr(a.gp_pair_cutoff));
    add("gp_pair_cutoff_width", dstr(a.gp_pair_cutoff_width));
    add("orient_file", a.orient_file);
    add("gp_observation_archive", a.gp_observation_archive);
    add("gp_seed_archive", a.gp_seed_archive);
    add("gp_init", a.gp_init);
    add("restart", a.restart);
    add("gp_population_prior", a.gp_population_prior);
    add("gp_seed_noise", a.gp_seed_noise);
    add("gp_fit_only", a.gp_fit_only);
    add("gp_fit_warm_start", bstr(a.gp_fit_warm_start));
    add("gp_fit_full_data", bstr(a.gp_fit_full_data));
    add("gp_fit_check_gradient", bstr(a.gp_fit_check_gradient));
    add("gp_nonperiodic", bstr(a.gp_nonperiodic));
    add("secant_hessian_method", a.secant_hessian_method);
    add("secant_hessian_consistency", bstr(a.secant_hessian_consistency));
    add("secant_quadratic_mean", bstr(a.secant_quadratic_mean));
    add("secant_seed_curvature", bstr(a.secant_seed_curvature));
    add("secant_consistency_tolerance", dstr(a.secant_consistency_tolerance));
    add("secant_fd_step", dstr(a.secant_fd_step));
    add("gp_seed_con_forces", bstr(a.gp_seed_con_forces));
    add("dimer_project_rotations", bstr(a.dimer_project_rotations));
    add("dimer_index_recovery", bstr(a.dimer_index_recovery));
    add("force_stop_certificate", bstr(a.force_stop_certificate));
    add("dimer_energy_floor", dstr(a.dimer_energy_floor));
    add("dimer_index_frequency_resolution",
        dstr(a.dimer_index_frequency_resolution));
    add("gp_dimer_trace", a.gp_dimer_trace);
    add("model_path", a.model_path);
    add("potential", a.potential);
    add("potential_set", bstr(a.potential_set));
    add("potential_config", a.potential_config);
    add("potential_parameters", std::to_string(a.potential_parameters.size()));
    add("potential_overrides",
        join(std::vector<std::string>(a.potential_overrides.begin(),
                                      a.potential_overrides.end())));
    add("oracle_path", a.oracle_path);
    add("potential_library", a.potential_library);
    add("potential_params", a.potential_params);
    add("potential_payload", std::to_string(a.potential_payload.size()));
    add("plugin_name", a.plugin_name);
    add("engine_dir", a.engine_dir);
    add("device", a.device);
    add("task_name", a.task_name);
    add("uma_charge", std::to_string(a.uma_charge));
    add("uma_spin", std::to_string(a.uma_spin));
    add("cpmd_scf_max_iter", std::to_string(a.cpmd_scf_max_iter));
    add("cpmd_scf_convergence", dstr(a.cpmd_scf_convergence));
    add("cp2k_max_scf", std::to_string(a.cp2k_max_scf));
    add("cp2k_eps_scf", dstr(a.cp2k_eps_scf));
    add("lammps_params", a.lammps_params);
    add("mopac_charge", std::to_string(a.mopac_charge));
    add("mopac_spin", std::to_string(a.mopac_spin));
    add("mopac_model", std::to_string(a.mopac_model));
    add("nwchem_basis", a.nwchem_basis);
    add("nwchem_theory", a.nwchem_theory);
    add("nwchem_scf_type", a.nwchem_scf_type);
    add("nwchem_dft_xc", a.nwchem_dft_xc);
    add("nwchem_dft_energy_convergence", dstr(a.nwchem_dft_energy_convergence));
    add("nwchem_charge", std::to_string(a.nwchem_charge));
    add("nwchem_multiplicity", std::to_string(a.nwchem_multiplicity));
    add("curvature_mode", a.curvature_mode);
    add("actdist_fro", dstr(a.actdist_fro));
    add("evict_frozen", bstr(a.evict_frozen));
    add("nn_frozen", std::to_string(a.nn_frozen));
    add("nn_auto", bstr(a.nn_auto));
    add("linalg_threads", std::to_string(a.linalg_threads));
    add("max_wall_seconds", dstr(a.max_wall_seconds));
    add("linalg_mode",
        std::string(gpr::linalg::distributedFactorizationName(a.linalg_mode)));
    add("oracle_batch_chunk", std::to_string(a.oracle_batch_chunk));
    add("kernel_threads", std::to_string(a.kernel_threads));
    add("environment_gpu_library", a.environment_gpu_library);
    add("training_product_library", a.training_product_library);
    add("variance_convention", a.variance_convention);
    add("stable_posterior_variance", bstr(a.stable_posterior_variance));
    add("uncertainty_mode", a.uncertainty_mode);
    add("hyperparameter_mode", a.hyperparameter_mode);
    add("hyperparameter_objective", a.hyperparameter_objective);
    add("use_hssvd", bstr(a.use_hssvd));
    add("principled_nugget", bstr(a.principled_nugget));
    add("subset_failure_escalation", bstr(a.subset_failure_escalation));
    add("gp_initial_log_move", dstr(a.gp_initial_log_move));
    add("gp_initial_log_move_whole_session",
        bstr(a.gp_initial_log_move_whole_session));
    add("skip_unchanged_subset_fit", bstr(a.skip_unchanged_subset_fit));
    add("kappa_max", dstr(a.kappa_max));
    add("use_hssvd_objective_contractions",
        bstr(a.use_hssvd_objective_contractions));
    add("hssvd_dual_chop_tol", dstr(a.hssvd_dual_chop_tol));
    add("hssvd_dual_randomized_sketch",
        std::to_string(a.hssvd_dual_randomized_sketch));
    add("hssvd_dual_lapack_rrr", bstr(a.hssvd_dual_lapack_rrr));
    add("hssvd_local_active_set_size",
        std::to_string(a.hssvd_local_active_set_size));
    add("hssvd_local_posterior_active_set_size",
        std::to_string(a.hssvd_local_posterior_active_set_size));
    add("disable_output_norm", bstr(a.disable_output_norm));
    add("output_scale_floor", bstr(a.output_scale_floor));
    add("use_zbl_prior_mean", bstr(a.use_zbl_prior_mean));
    add("use_rigid_null_deflation", bstr(a.use_rigid_null_deflation));
    add("use_ff_prior_mean", bstr(a.use_ff_prior_mean));
    add("gp_prior_mean_potential", a.gp_prior_mean_potential);
    add("learn_noise", bstr(a.learn_noise));
    add("robust_nu", dstr(a.robust_nu));
    add("ls_prior", bstr(a.ls_prior));
    add("lognormal_magn_prior", bstr(a.lognormal_magn_prior));
    add("model_profile", a.model_profile);
    add("variance_accept_tau", dstr(a.variance_accept_tau));
    add("variance_accept_tau_relative", dstr(a.variance_accept_tau_relative));
    add("theta_shift_skip_tol", dstr(a.theta_shift_skip_tol));
    add("theta_shift_skip_auto", bstr(a.theta_shift_skip_auto));
    add("gp_map_warm_start", bstr(a.gp_map_warm_start));
    add("scalapack_block_size", std::to_string(a.scalapack_block_size));
    add("scalapack_nprow", std::to_string(a.scalapack_nprow));
    add("gp_anneal_stage", bstr(a.gp_anneal_stage));
    add("gp_anneal_budget", std::to_string(a.gp_anneal_budget));
    add("gp_anneal_replicas", std::to_string(a.gp_anneal_replicas));
    add("gp_anneal_every", std::to_string(a.gp_anneal_every));
    add("gp_variance_subset", std::to_string(a.gp_variance_subset));
    add("gp_max_observations", std::to_string(a.gp_max_observations));
    add("report_level", std::to_string(a.report_level));
    add("report_level_provided", bstr(a.report_level_provided));
    add("dimer_imspe_soft_threshold", dstr(a.dimer_imspe_soft_threshold));
    add("dimer_imspe_history_size", std::to_string(a.dimer_imspe_history_size));
    add("dimer_pre_oracle_emd_near_skip",
        bstr(a.dimer_pre_oracle_emd_near_skip));
    add("dimer_hssvd_analytic_curvature",
        std::to_string(a.dimer_hssvd_analytic_curvature));
    add("use_psis_laplace", bstr(a.use_psis_laplace));
    add("use_psis_deterministic", bstr(a.use_psis_deterministic));
    add("use_delta_method", bstr(a.use_delta_method));
    add("rff_features", std::to_string(a.rff_features));
    add("rff_force_tol_fraction", dstr(a.rff_force_tol_fraction));
    add("profile_dimer_times", bstr(a.profile_dimer_times));
    add("max_outer_iterations", std::to_string(a.max_outer_iterations));
    add("dimer_kappa_beta", dstr(a.dimer_kappa_beta));
    add("uncertainty_aware_rotation", bstr(a.uncertainty_aware_rotation));
    add("profile_energy_split", bstr(a.profile_energy_split));
    add("profile_gradient_split", bstr(a.profile_gradient_split));
    add("eval_image1_each_phase", std::to_string(a.eval_image1_each_phase));
    add("convergence_force_norm", a.convergence_force_norm);
    add("converged_force", dstr(a.converged_force));
    add("mlflow_store", a.mlflow_store);
    add("mlflow_tracking_uri", a.mlflow_tracking_uri);
    add("mlflow_experiment", a.mlflow_experiment);
    add("mlflow_run_name", a.mlflow_run_name);
    add("mlflow_tags", join(a.mlflow_tags));
    add("mlflow_timeout_seconds", dstr(a.mlflow_timeout_seconds));
    add("no_cite", bstr(a.no_cite));

    std::sort(lines.begin(), lines.end());
    return lines;
}

}  // namespace gprd::driver
