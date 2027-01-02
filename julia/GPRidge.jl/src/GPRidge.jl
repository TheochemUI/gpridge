"""
    GPRidge

Calls the installed `libgpridge` C library. The solvers stay in that
library. Set `GPRIDGE_LIBRARY` to the shared library, or let pkg-config
find `gpridge` (`PKG_CONFIG_PATH`). `libgpridge` also needs `librgpot`
from the same directory; this module loads that dependency itself.

A failed library call throws [`GPRidgeError`](@ref). `message` is the C
`gpr_last_error_message()`.
"""
module GPRidge

using Libdl

const oracle_c = Ref{Ptr{Cvoid}}(C_NULL)
const hvp_c = Ref{Ptr{Cvoid}}(C_NULL)
const force_c = Ref{Ptr{Cvoid}}(C_NULL)
const force_u_c = Ref{Ptr{Cvoid}}(C_NULL)

include("types.jl")
include("library.jl")
# A plain global, not a Ref: from Julia 1.13 the library of a ccall is a name,
# not an expression.
global lib::String = ""
include("capi.jl")

export version, version_components, abi_version, abi_check,
       last_error, last_error_message, last_error_copy, last_status, status_name,
       backend_name, backend_requires_mpi, mpi_initialized, mpi_world_rank, mpi_world_size,
       omp_max_threads, set_linalg_threads,
       set_training_product, training_product_configured, check_model_package,
       set_prior_mean_potential,
       train_phase_reset, train_phase_read, train_phase_read_leaves,
       GPRidgeError, Atoms, Model, Potential, BayesianQuadrature,
       BQConfig, BQIntegralReport, BQUncertainty, BQLooReport, BQFitReport,
       GPR_BQ_KERNEL_SE, GPR_BQ_KERNEL_MATERN32_PRODUCT,
       GPR_BQ_KERNEL_MATERN52_PRODUCT, GPR_BQ_KERNEL_MATERN32_ISOTROPIC,
       GPR_BQ_KERNEL_MATERN52_ISOTROPIC, GPR_BQ_HYPER_FIXED,
       GPR_BQ_HYPER_ML, GPR_BQ_HYPER_MAP, GPR_BQ_HYPER_TP_MARGINAL,
       GPR_BQ_HYPER_MARGINALIZED, GPR_BQ_MEASURE_LEBESGUE_BOX,
       GPR_BQ_MEASURE_UNIFORM_BOX, GPR_BQ_MEASURE_GAUSSIAN,
       GPR_BQ_BASIS_FOLLOW_CONFIG, GPR_BQ_BASIS_NONE, GPR_BQ_BASIS_CONSTANT, GPR_BQ_BASIS_AFFINE,
       atoms_config_defaults, atoms_simple_config,
       model_config_defaults, dimer_config_defaults, neb_config_defaults,
       local_band_config_defaults, periodic_band_config_defaults,
       minimize_config_defaults, ocineb_config_defaults, bq_config_defaults,
       bq_reset!, bq_dimension, bq_n_observations, bq_n_lengthscales,
       bq_train!, bq_train_bounded!, bq_append!, bq_fit_hyperparameters!, bq_lengthscales,
       bq_set_lengthscales!, bq_magn_sigma2, bq_set_magn_sigma2!,
       bq_extra_sigma2, bq_set_extra_sigma2!, bq_predict, bq_kernel_mean,
       bq_kernel_double_integral, bq_set_basis!, bq_basis,
       bq_integrate_measure, bq_integrate_uncertainty, bq_integrate, bq_integrate_report,
       bq_integrate_cumulative, bq_sample_cumulative,
       bq_candidate_variance_reduction, bq_select_batch_candidates,
       bq_calibrate_loo, bq_calibrate_loo_scores,
       FreeEnergySurrogate, FESConfig, FESRateConfig, FESRateReport,
       fes_config_defaults, fes_rate_config_defaults, fes_dimension,
       fes_n_observations, fes_noise_from_weights, fes_train!, fes_predict,
       fes_rate_path,
       ScalarSurrogate, sgp_n_observations, sgp_set_kernel!, sgp_set_mean_basis!,
       sgp_set_hyperparameters!, sgp_hyperparameters, sgp_observe!, sgp_fit!,
       sgp_predict, sgp_noise_reduction,
       HessianSurrogate, hgp_n_observations, hgp_hyperparameters, hgp_observe!,
       hgp_fit!, hgp_predict,
       ParameterSearch, psearch_set_allowed_values!, psearch_observe!,
       psearch_propose, psearch_best,
       GPR_PSEARCH_AXIS_LINEAR, GPR_PSEARCH_AXIS_LOG, GPR_PSEARCH_AXIS_INTEGER,
       atoms_simple, atoms_create, atoms_n_moving, atoms_n_pairtypes,
       model_create, model_type, model_init, model_train, model_update,
       model_train_marginal_likelihood, model_append_fixed,
       model_calibrate_forces, model_calibrate_loo,
       model_predict, model_predict_variance, model_predict_full, model_predict_batch,
       model_predict_energy_variance_interval, model_noise_floor_report,
       model_predict_hessian, model_predict_hessian_action, model_prediction_supported,
       model_prediction_factors, model_fit_iterations, model_fit_restarts,
       model_fit_stop_reason, model_fit_kept, build_report,
       set_tile_threads, tile_threads,
       model_set_rff_features, model_rff_selection,
       model_set_rigid_null_deflation, model_rigid_null_deflation,
       model_set_fit_rows, model_fit_rows, model_set_prior_mean_potential,
       model_n_lengthscales, model_lengthscales, model_set_lengthscales,
       model_magn_sigma2, model_set_magn_sigma2, model_sigma2, model_set_sigma2,
       model_jitter, model_set_hssvd_backend, model_hssvd_backend,
       model_alpha, model_tp_prefactor, model_n_observations,
       potential_from_force, potential_from_force_with_uncertainty,
       potential_from_name, minimize_potential,
       potential_force, potential_force_with_uncertainty,
       muller_brown, lennard_jones, leps, oracle_lj, oracle_muller_brown, oracle_leps,
       neb_search, neb_search_potential, neb_search_gp, neb_search_gp_potential,
       neb_search_local, neb_search_local_potential,
       neb_search_periodic, neb_search_periodic_potential,
       ocineb_search,        neb_request_index_certificate, neb_request_sidpp,
       neb_request_vibrational_stencil, neb_request_rgmin_method,
       neb_request_restart,
       dimer_search, dimer_search_raw, dimer_search_potential,
       dimer_search_training, training_config_defaults, TrainingConfig,
       minimize_request_max_inner_steps, minimize,
       DerivativeOptions, DerivativeReport, HtstOptions, HtstHalf,
       derivative_options_defaults, model_mean_hessian_batch,
       model_mean_hessian_action_batch, model_hessian_bilinear_covariance,
       model_hessian_trace_variance, model_posterior_variance_batch,
       model_posterior_covariance_batch,
       model_condition_fixed, model_condition_fixed_hessian,
       htst_options_defaults, htst_half_from_hessian,
       htst_half, htst_ln_prefactor, request_prefactor, search_prefactor,
       GPR_C_ABI_MAJOR, GPR_C_ABI_MINOR,
       GPR_SUCCESS, GPR_ERR_NULL_HANDLE, GPR_ERR_INVALID_ARG, GPR_ERR_NOT_TRAINED,
       GPR_ERR_ALLOC, GPR_ERR_CHOLESKY, GPR_ERR_OPTIMIZER, GPR_ERR_NOT_CONVERGED,
       GPR_ERR_SIZE_LIMIT, GPR_ERR_ORACLE, GPR_ERR_UNSUPPORTED, GPR_ERR_ABI, GPR_ERR_INTERNAL,
       GPR_ERR_OUT_OF_SUPPORT, GPR_ERR_UNIT_MISMATCH,
       GPR_MODEL_GP, GPR_MODEL_TP,
       GPR_BQ_KERNEL_SE, GPR_BQ_KERNEL_MATERN32_PRODUCT,
       GPR_BQ_KERNEL_MATERN52_PRODUCT, GPR_BQ_KERNEL_MATERN32_ISOTROPIC,
       GPR_BQ_KERNEL_MATERN52_ISOTROPIC, GPR_BQ_HYPER_FIXED,
       GPR_BQ_HYPER_ML, GPR_BQ_HYPER_MAP, GPR_BQ_HYPER_TP_MARGINAL,
       GPR_BQ_HYPER_MARGINALIZED,
       GPR_BQ_MEASURE_LEBESGUE_BOX, GPR_BQ_MEASURE_UNIFORM_BOX, GPR_BQ_MEASURE_GAUSSIAN,
       GPR_BQ_BASIS_FOLLOW_CONFIG, GPR_BQ_BASIS_NONE, GPR_BQ_BASIS_CONSTANT, GPR_BQ_BASIS_AFFINE,
       GPR_OPT_SCG, GPR_OPT_FACTORIZED,
       GPR_HSSVD_BACKEND_DEFAULT, GPR_HSSVD_BACKEND_HSSVD, GPR_HSSVD_BACKEND_CHOLESKY,
       NEB_STANDARD, NEB_AIE, NEB_OIE, NEB_GP_AIE, NEB_GP_OIE, NEB_GP_LOCAL,
       GPR_NEB_STANDARD, GPR_NEB_AIE, GPR_NEB_OIE, GPR_NEB_GP_AIE, GPR_NEB_GP_OIE, GPR_NEB_GP_LOCAL,
       GPR_ACQ_MAX_VARIANCE, GPR_ACQ_MAX_FORCE, GPR_ACQ_UCB, GPR_ACQ_THOMPSON,
       GPR_ACQ_IMSPE, GPR_ACQ_EI, GPR_ACQ_PRIORITY_CASCADE, GPR_ACQ_TPE, GPR_ACQ_PSBAX,
       NORM_L2, NORM_LINF, NORM_MAX_ATOM, GPR_NORM_L2, GPR_NORM_LINF, GPR_NORM_MAX_ATOM,
       GPR_DIST_MAX_1D_LOG, GPR_DIST_RMSD, GPR_DIST_EMD,
       GPR_UQ_MAP, GPR_UQ_BMA, GPR_UQ_LAPLACE, GPR_UQ_EB, GPR_UQ_SVGD, GPR_UQ_LAPLACE_SLICE,
       GPR_HOPT_SCG, GPR_HOPT_INLA, GPR_HOPT_MAP_LBFGS, GPR_HOPT_RGMIN_SCG,
       GPR_HOPT_RGMIN_OPT, GPR_HOBJ_NLML, GPR_HOBJ_LOO,
       GPR_PERIODIC_BAND_LINEAR, GPR_PERIODIC_BAND_IDPP, GPR_PERIODIC_BAND_SIDPP,
       GPR_DIMER_STOP_UNSPECIFIED, GPR_DIMER_STOP_FORCE_CONVERGED,
       GPR_DIMER_STOP_MEASURED_NON_DESCENT, GPR_DIMER_STOP_DEGENERATE_PROBE,
       GPR_DIMER_STOP_UNINFORMATIVE_ROTATION, GPR_DIMER_STOP_ALIGNMENT_LOSS,
       GPR_DIMER_STOP_ITERATION_BUDGET, GPR_DIMER_STOP_INTERATOMIC_COLLAPSE,
       GPR_DIMER_STOP_INVALID_ATOMS, GPR_DIMER_STOP_ORACLE_BUDGET,
       GPR_DIMER_STOP_INVALID_PARAMETERS, GPR_DIMER_STOP_MEASURED_INDEX_ZERO,
       GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP,
       GPR_NEB_NOT_CONVERGED, GPR_NEB_FORCE_TOLERANCE, GPR_NEB_MODEL_NOISE_FLOOR,
       GPR_ENERGY_UNIT_NATIVE, GPR_ENERGY_UNIT_EV, GPR_ENERGY_UNIT_HARTREE,
       GPR_ENERGY_UNIT_KCAL_PER_MOL, GPR_ENERGY_UNIT_KJ_PER_MOL,
       GPR_LENGTH_UNIT_NATIVE, GPR_LENGTH_UNIT_ANGSTROM, GPR_LENGTH_UNIT_BOHR,
       GPR_LENGTH_UNIT_NANOMETER,
       GPR_HTST_REFINED, GPR_HTST_MEASURED, GPR_HTST_SURROGATE,
       GPR_HTST_MINIMUM, GPR_HTST_SADDLE,
       GPR_HTST_OK, GPR_HTST_NOT_CONVERGED, GPR_HTST_WRONG_INDEX, GPR_HTST_UNAVAILABLE,
       GPR_HTST_SOURCE_REFINED, GPR_HTST_SOURCE_MEASURED, GPR_HTST_SOURCE_STENCIL,
       GPR_HTST_SOURCE_SURROGATE, GPR_HTST_SOURCE_CONDITIONED,
       GPR_HTST_REACTANT, GPR_HTST_TRANSITION,
       GPR_HTST_PRODUCT, GPR_HTST_OMEGA_EV_ANGSTROM_AMU

function __init__()
    check_layout()
    oracle_c[] = @cfunction(oracle_trampoline, Cvoid,
                            (Cint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
    hvp_c[] = @cfunction(hvp_trampoline, Cvoid,
                         (Cint, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
    force_c[] = @cfunction(force_trampoline, Cvoid,
                           (Clong, Ptr{Cdouble}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cdouble},
                            Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
    force_u_c[] = @cfunction(force_with_uncertainty_trampoline, Cvoid,
                             (Clong, Ptr{Cdouble}, Ptr{Cint}, Ptr{Cdouble}, Ptr{Cdouble},
                              Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cdouble}, Ptr{Cvoid}))
    global lib = open_library()
    abi_check()
    return nothing
end

end
