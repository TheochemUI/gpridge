\name{capi_parity}
\alias{abi_check_version}
\alias{abi_version}
\alias{atoms_config_defaults}
\alias{atoms_simple_config}
\alias{backend_requires_mpi}
\alias{check_model_package}
\alias{dimer_config_defaults}
\alias{dimer_search_potential}
\alias{dimer_search_raw}
\alias{gpr_constants}
\alias{last_error}
\alias{last_error_copy}
\alias{last_status}
\alias{leps}
\alias{local_band_config_defaults}
\alias{minimize}
\alias{minimize_config_defaults}
\alias{minimize_request_max_inner_steps}
\alias{model_alpha}
\alias{model_append_fixed}
\alias{model_calibrate_forces}
\alias{model_calibrate_loo}
\alias{model_config_defaults}
\alias{model_fit_iterations}
\alias{model_fit_restarts}
\alias{model_fit_stop_reason}
\alias{model_jitter}
\alias{model_n_lengthscales}
\alias{model_noise_floor_report}
\alias{model_predict_batch}
\alias{model_predict_energy_variance_interval}
\alias{model_predict_full}
\alias{model_predict_hessian}
\alias{model_predict_hessian_action}
\alias{model_prediction_factors}
\alias{model_prediction_supported}
\alias{model_rff_selection}
\alias{model_rigid_null_deflation}
\alias{model_set_lengthscales}
\alias{model_set_magn_sigma2}
\alias{model_set_rff_features}
\alias{model_set_rigid_null_deflation}
\alias{model_set_sigma2}
\alias{model_sigma2}
\alias{model_tp_prefactor}
\alias{model_train_marginal_likelihood}
\alias{model_type}
\alias{model_update}
\alias{mpi_initialized}
\alias{mpi_world_rank}
\alias{mpi_world_size}
\alias{neb_config_defaults}
\alias{neb_request_index_certificate}
\alias{neb_request_sidpp}
\alias{neb_request_vibrational_stencil}
\alias{neb_search_gp}
\alias{neb_search_gp_potential}
\alias{neb_search_local_potential}
\alias{neb_search_periodic_potential}
\alias{neb_search_potential}
\alias{ocineb_config_defaults}
\alias{ocineb_search}
\alias{omp_max_threads}
\alias{oracle_leps}
\alias{oracle_lj}
\alias{oracle_muller_brown}
\alias{periodic_band_config_defaults}
\alias{potential_force}
\alias{potential_force_with_uncertainty}
\alias{potential_from_force}
\alias{potential_from_force_with_uncertainty}
\alias{set_library_serial}
\alias{set_linalg_mode}
\alias{set_linalg_threads}
\alias{set_training_product}
\alias{train_phase_read}
\alias{train_phase_read_leaves}
\alias{train_phase_reset}
\alias{training_product_configured}
\alias{version_components}
\title{Additional C API ABI 1.21 wrappers}
\description{
Wrappers exposing the full C API (ABI 1.21) of libgpr_optim, including
mean Hessian-vector products, kernel support queries, RFF selection,
potential handles with uncertainty, runtime configuration, minimizer,
GP-accelerated NEB, and enum constants.
}
\usage{
gpr_constants()
version_components()
abi_version()
abi_check_version(major, minor)
last_error()
last_error_copy(capacity = 256L)
last_status()
backend_requires_mpi()
mpi_initialized()
mpi_world_rank()
mpi_world_size()
omp_max_threads()
set_linalg_mode(mode)
set_linalg_threads(threads)
set_library_serial(enabled)
set_training_product(spec)
training_product_configured()
check_model_package(path)
train_phase_reset()
train_phase_read()
train_phase_read_leaves()
atoms_config_defaults()
atoms_simple_config(n_atoms)
model_config_defaults()
dimer_config_defaults()
neb_config_defaults()
local_band_config_defaults()
periodic_band_config_defaults()
minimize_config_defaults()
ocineb_config_defaults()
model_type(model)
model_update(model, positions, energies, gradients, checked = TRUE)
model_train_marginal_likelihood(model, positions, energies, gradients)
model_append_fixed(model, positions, energies, gradients)
model_calibrate_forces(model, positions, gradients, nominal_probability)
model_calibrate_loo(model, nominal_probability)
model_predict_full(model, query, checked = TRUE)
model_predict_batch(model, queries, with_variance = TRUE, checked = TRUE)
model_predict_energy_variance_interval(model, queries, checked = TRUE)
model_noise_floor_report(model)
model_predict_hessian(model, query)
model_predict_hessian_action(model, query, direction, checked = TRUE)
model_prediction_supported(model, query, checked = TRUE)
model_prediction_factors(model, query, capacity = 1024L)
model_fit_iterations(model)
model_fit_restarts(model)
model_fit_stop_reason(model)
model_set_rff_features(model, n_features, force_tol_fraction = 0)
model_rff_selection(model)
model_set_rigid_null_deflation(model, enabled)
model_rigid_null_deflation(model)
model_n_lengthscales(model)
model_set_lengthscales(model, values)
model_set_magn_sigma2(model, value)
model_sigma2(model)
model_set_sigma2(model, value)
model_jitter(model)
model_alpha(model, capacity)
model_tp_prefactor(model)
potential_from_force(force)
potential_from_force_with_uncertainty(force)
potential_force(pot, positions, atomic_numbers, box = NULL)
potential_force_with_uncertainty(pot, positions, atomic_numbers, box = NULL)
leps(r)
oracle_lj(x, n_atoms, epsilon = 1, sigma = 1)
oracle_muller_brown(xy)
oracle_leps(r)
neb_request_index_certificate(enable, step = 0)
neb_request_sidpp(enable)
neb_request_vibrational_stencil(mode)
neb_search_potential(pot, atomic_numbers, box, reactant, product, n_images, mode = NULL, max_outer_iter = NULL, conv_tol = NULL, verbose = NULL)
neb_search_gp(oracle, atoms, reactant, product, n_images, mode = "gp_oie", max_outer_iter = NULL, conv_tol = NULL, verbose = NULL)
neb_search_gp_potential(pot, atoms, reactant, product, n_images, box = NULL, mode = "gp_oie", max_outer_iter = NULL, conv_tol = NULL, verbose = NULL)
neb_search_local_potential(pot, atomic_numbers, reactant, product, n_images, box = NULL, atoms = NULL, max_outer_iter = NULL, conv_tol = NULL, verbose = NULL, initial_sweep = NULL, inner_max = NULL, refit_iters = NULL)
neb_search_periodic_potential(pot, atomic_numbers, box, reactant, product, n_images, atoms = NULL, fmax = NULL, steps = NULL, verbose = NULL, convergence_norm = NULL)
ocineb_search(oracle, atoms, reactant, product, n_images, mode = "gp_oie", max_outer_iter = NULL, conv_tol = NULL, verbose = NULL, use_mmf = NULL)
dimer_search_raw(force, atoms, positions, orientation, force_tol = NULL, report_level = NULL)
dimer_search_potential(pot, atoms, positions, orientation, force_tol = NULL, report_level = NULL)
minimize_request_max_inner_steps(max_inner_steps)
minimize(oracle, x_init, atoms, conv_tol = NULL, max_iter = NULL, max_oracle_calls = NULL, verbose = NULL)
}
\arguments{
\item{major, minor}{ABI version integers.}
\item{capacity}{Buffer size in bytes or doubles.}
\item{mode, threads, enabled, spec, path}{Runtime configuration options.}
\item{n_atoms, epsilon, sigma, x, xy, r}{Analytical potential parameters.}
\item{model, atoms, pot}{Library opaque handles.}
\item{positions, energies, gradients, query, queries, direction, values, value, with_variance, checked, n_features, force_tol_fraction}{Model arguments.}
\item{nominal_probability}{Target force-interval coverage probability.}
\item{force, oracle, atomic_numbers, box, reactant, product, n_images, max_outer_iter, conv_tol, verbose, initial_sweep, inner_max, refit_iters, fmax, steps, convergence_norm, use_mmf, orientation, force_tol, report_level, x_init, max_iter, max_oracle_calls, max_inner_steps, enable, step}{Search and potential arguments.}
}
\value{
See individual C API functions in \code{gpr_optim_c.h}.
\code{model_fit_iterations} and the \code{optimizer_iterations} field of the
marginal-likelihood report count the SCG steps plus the L-BFGS fallback steps
with rgmin, and the SCG steps only with the builtin SCG.
}
