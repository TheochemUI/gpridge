\name{capi_parity}
\alias{capi_parity}
\title{Additional C API ABI 1.25 wrappers}
\description{
Wrappers exposing the full C API (ABI 1.25) of libgpr_optim, including
mean Hessian-vector products, kernel support queries, RFF selection,
potential handles with uncertainty, runtime configuration, minimizer,
GP-accelerated NEB, and enum constants.
}
\value{
See individual C API functions in \code{gpr_optim_c.h}.
\code{model_fit_iterations} and the \code{optimizer_iterations} field of the
marginal-likelihood report count the SCG steps plus the L-BFGS fallback steps
with rgmin, and the SCG steps only with the builtin SCG.
}
\seealso{
\code{\link{abi_check_version}}
\code{\link{abi_version}}
\code{\link{atoms_config_defaults}}
\code{\link{atoms_simple_config}}
\code{\link{backend_requires_mpi}}
\code{\link{check_model_package}}
\code{\link{dimer_config_defaults}}
\code{\link{dimer_search_potential}}
\code{\link{dimer_search_raw}}
\code{\link{gpr_constants}}
\code{\link{last_error}}
\code{\link{last_error_copy}}
\code{\link{last_status}}
\code{\link{leps}}
\code{\link{local_band_config_defaults}}
\code{\link{minimize}}
\code{\link{minimize_config_defaults}}
\code{\link{minimize_request_max_inner_steps}}
\code{\link{model_alpha}}
\code{\link{model_append_fixed}}
\code{\link{model_calibrate_forces}}
\code{\link{model_calibrate_loo}}
\code{\link{model_config_defaults}}
\code{\link{model_fit_iterations}}
\code{\link{model_fit_restarts}}
\code{\link{model_fit_stop_reason}}
\code{\link{model_jitter}}
\code{\link{model_n_lengthscales}}
\code{\link{model_noise_floor_report}}
\code{\link{model_predict_batch}}
\code{\link{model_predict_energy_variance_interval}}
\code{\link{model_predict_full}}
\code{\link{model_predict_hessian}}
\code{\link{model_predict_hessian_action}}
\code{\link{model_prediction_factors}}
\code{\link{model_prediction_supported}}
\code{\link{model_rff_selection}}
\code{\link{model_rigid_null_deflation}}
\code{\link{model_set_lengthscales}}
\code{\link{model_set_magn_sigma2}}
\code{\link{model_set_rff_features}}
\code{\link{model_set_rigid_null_deflation}}
\code{\link{model_set_sigma2}}
\code{\link{model_sigma2}}
\code{\link{model_tp_prefactor}}
\code{\link{model_train_marginal_likelihood}}
\code{\link{model_type}}
\code{\link{model_update}}
\code{\link{mpi_initialized}}
\code{\link{mpi_world_rank}}
\code{\link{mpi_world_size}}
\code{\link{neb_config_defaults}}
\code{\link{neb_request_index_certificate}}
\code{\link{neb_request_sidpp}}
\code{\link{neb_request_vibrational_stencil}}
\code{\link{neb_search_gp}}
\code{\link{neb_search_gp_potential}}
\code{\link{neb_search_local_potential}}
\code{\link{neb_search_periodic_potential}}
\code{\link{neb_search_potential}}
\code{\link{ocineb_config_defaults}}
\code{\link{ocineb_search}}
\code{\link{omp_max_threads}}
\code{\link{oracle_leps}}
\code{\link{oracle_lj}}
\code{\link{oracle_muller_brown}}
\code{\link{periodic_band_config_defaults}}
\code{\link{potential_force}}
\code{\link{potential_force_with_uncertainty}}
\code{\link{potential_from_force}}
\code{\link{potential_from_force_with_uncertainty}}
\code{\link{set_library_serial}}
\code{\link{set_linalg_mode}}
\code{\link{set_linalg_threads}}
\code{\link{set_training_product}}
\code{\link{train_phase_read}}
\code{\link{train_phase_read_leaves}}
\code{\link{train_phase_reset}}
\code{\link{training_product_configured}}
\code{\link{version_components}}
}
