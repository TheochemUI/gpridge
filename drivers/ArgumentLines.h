// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#pragma once

#include <algorithm>
#include <concepts>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace gpr::cli {

/// @brief Format driver settings for both the run record and the command dump.
class ArgumentLines {
public:
    void operator()(const std::string& key, const std::string& value)
    {
        lines_.push_back(key + "=" + value);
    }

    void operator()(const std::string& key, const char* value)
    {
        (*this)(key, std::string(value ? value : ""));
    }

    void operator()(const std::string& key, bool value)
    {
        (*this)(key, value ? "true" : "false");
    }

    template <std::integral T>
    void operator()(const std::string& key, T value)
    {
        (*this)(key, std::to_string(value));
    }

    void operator()(const std::string& key, double value)
    {
        // SCF thresholds below 1e-6 must survive a round trip.
        std::ostringstream text;
        text.imbue(std::locale::classic());
        text << std::setprecision(std::numeric_limits<double>::max_digits10)
             << value;
        (*this)(key, text.str());
    }

    void list(const std::string& key, const auto& values)
    {
        std::string text;
        for (auto it = values.begin(); it != values.end(); ++it) {
            if (it != values.begin()) text += ',';
            text += *it;
        }
        (*this)(key, text);
    }

    std::vector<std::string> sorted() &&
    {
        std::sort(lines_.begin(), lines_.end());
        return std::move(lines_);
    }

private:
    std::vector<std::string> lines_;
};

/// @brief Give both drivers the same keys and precision for shared settings.
inline void recordSharedArguments(ArgumentLines& add, const auto& a)
{
    add("config_file", a.config_file);
    add("converged_force", a.converged_force);
    add("convergence_force_norm", a.convergence_force_norm);
    add("cp2k_eps_scf", a.cp2k_eps_scf);
    add("cp2k_max_scf", a.cp2k_max_scf);
    add("cpmd_scf_convergence", a.cpmd_scf_convergence);
    add("cpmd_scf_max_iter", a.cpmd_scf_max_iter);
    add("device", a.device);
    add("dimer_kappa_beta", a.dimer_kappa_beta);
    add("disable_output_norm", a.disable_output_norm);
    add("engine_dir", a.engine_dir);
    add("environment_gpu_library", a.environment_gpu_library);
    add("evict_frozen", a.evict_frozen);
    add("gp_active_posterior", a.gp_active_posterior);
    add("gp_additive_pair_residuals", a.gp_additive_pair_residuals);
    add("gp_anneal_budget", a.gp_anneal_budget);
    add("gp_anneal_every", a.gp_anneal_every);
    add("gp_anneal_replicas", a.gp_anneal_replicas);
    add("gp_anneal_stage", a.gp_anneal_stage);
    add("gp_atomic_environments", a.gp_atomic_environments);
    add("gp_environment_residual_descriptor",
        a.gp_environment_residual_descriptor);
    add("gp_environment_residuals", a.gp_environment_residuals);
    add("gp_environment_types", a.gp_environment_types);
    add("gp_init", a.gp_init);
    add("gp_initial_log_move", a.gp_initial_log_move);
    add("gp_map_warm_start", a.gp_map_warm_start);
    add("gp_metric_kernel", a.gp_metric_kernel);
    add("gp_metric_kernel_only", a.gp_metric_kernel_only);
    add("gp_nonperiodic", a.gp_nonperiodic);
    add("gp_observation_archive", a.gp_observation_archive);
    add("gp_pair_cutoff", a.gp_pair_cutoff);
    add("gp_pair_cutoff_width", a.gp_pair_cutoff_width);
    add("gp_population_prior", a.gp_population_prior);
    add("gp_prior_mean_potential", a.gp_prior_mean_potential);
    add("gp_prior_mean_statistic", a.gp_prior_mean_statistic);
    add("gp_seed_con_forces", a.gp_seed_con_forces);
    add("gp_variance_subset", a.gp_variance_subset);
    add("hssvd_dual_chop_tol", a.hssvd_dual_chop_tol);
    add("hssvd_dual_lapack_rrr", a.hssvd_dual_lapack_rrr);
    add("hssvd_dual_randomized_sketch", a.hssvd_dual_randomized_sketch);
    add("hssvd_local_active_set_size", a.hssvd_local_active_set_size);
    add("hssvd_local_posterior_active_set_size",
        a.hssvd_local_posterior_active_set_size);
    add("hyperparameter_mode", a.hyperparameter_mode);
    add("hyperparameter_objective", a.hyperparameter_objective);
    add("kappa_max", a.kappa_max);
    add("kernel_threads", a.kernel_threads);
    add("lammps_params", a.lammps_params);
    add("linalg_threads", a.linalg_threads);
    add("lognormal_magn_prior", a.lognormal_magn_prior);
    add("ls_prior", a.ls_prior);
    add("max_wall_seconds", a.max_wall_seconds);
    add("mlflow_experiment", a.mlflow_experiment);
    add("mlflow_run_name", a.mlflow_run_name);
    add("mlflow_store", a.mlflow_store);
    add.list("mlflow_tags", a.mlflow_tags);
    add("mlflow_timeout_seconds", a.mlflow_timeout_seconds);
    add("mlflow_tracking_uri", a.mlflow_tracking_uri);
    add("model_path", a.model_path);
    add("model_profile", a.model_profile);
    add("mopac_charge", a.mopac_charge);
    add("mopac_model", a.mopac_model);
    add("mopac_spin", a.mopac_spin);
    add("nn_auto", a.nn_auto);
    add("nn_frozen", a.nn_frozen);
    add("no_cite", a.no_cite);
    add("nwchem_basis", a.nwchem_basis);
    add("nwchem_charge", a.nwchem_charge);
    add("nwchem_dft_energy_convergence", a.nwchem_dft_energy_convergence);
    add("nwchem_dft_xc", a.nwchem_dft_xc);
    add("nwchem_multiplicity", a.nwchem_multiplicity);
    add("nwchem_scf_type", a.nwchem_scf_type);
    add("nwchem_theory", a.nwchem_theory);
    add("oracle_batch_chunk", a.oracle_batch_chunk);
    add("oracle_path", a.oracle_path);
    add("oracle_stencil_output", a.oracle_stencil_output);
    add("oracle_stencil_step", a.oracle_stencil_step);
    add("output_scale_floor", a.output_scale_floor);
    add("plugin_name", a.plugin_name);
    add("potential", a.potential);
    add("potential_config", a.potential_config);
    add("potential_library", a.potential_library);
    add.list("potential_overrides", a.potential_overrides);
    add("potential_parameters", a.potential_parameters.size());
    add("potential_params", a.potential_params);
    add("potential_payload", a.potential_payload.size());
    add("principled_nugget", a.principled_nugget);
    add("profile_energy_split", a.profile_energy_split);
    add("profile_gradient_split", a.profile_gradient_split);
    add("restart", a.restart);
    add("rff_force_tol_fraction", a.rff_force_tol_fraction);
    add("scalapack_block_size", a.scalapack_block_size);
    add("scalapack_nprow", a.scalapack_nprow);
    add("secant_consistency_tolerance", a.secant_consistency_tolerance);
    add("secant_fd_step", a.secant_fd_step);
    add("secant_hessian_consistency", a.secant_hessian_consistency);
    add("secant_hessian_method", a.secant_hessian_method);
    add("secant_quadratic_mean", a.secant_quadratic_mean);
    add("secant_seed_curvature", a.secant_seed_curvature);
    add("stable_posterior_variance", a.stable_posterior_variance);
    add("task_name", a.task_name);
    add("theta_shift_skip_auto", a.theta_shift_skip_auto);
    add("theta_shift_skip_tol", a.theta_shift_skip_tol);
    add("training_product_library", a.training_product_library);
    add("uma_charge", a.uma_charge);
    add("uma_spin", a.uma_spin);
    add("uncertainty_mode", a.uncertainty_mode);
    add("use_delta_method", a.use_delta_method);
    add("use_ff_prior_mean", a.use_ff_prior_mean);
    add("use_hssvd_objective_contractions", a.use_hssvd_objective_contractions);
    add("use_psis_deterministic", a.use_psis_deterministic);
    add("use_psis_laplace", a.use_psis_laplace);
    add("use_rigid_null_deflation", a.use_rigid_null_deflation);
    add("use_zbl_prior_mean", a.use_zbl_prior_mean);
    add("variance_accept_tau", a.variance_accept_tau);
    add("variance_accept_tau_relative", a.variance_accept_tau_relative);
    add("variance_convention", a.variance_convention);
    add("vibrational_stencil", a.vibrational_stencil);
}

}  // namespace gpr::cli
