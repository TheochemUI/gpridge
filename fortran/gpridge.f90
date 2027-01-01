! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers
!
! Ergonomic Fortran module for gpridge.
! Wraps the C API with derived types, type-bound procedures, and finalizers.

module gpridge
  use, intrinsic :: iso_c_binding
  implicit none
  private

  ! =====================================================================
  ! Error codes
  ! =====================================================================
  integer(c_int), parameter, public :: GPR_SUCCESS          =   0
  integer(c_int), parameter, public :: GPR_ERR_NULL_HANDLE  =  -1
  integer(c_int), parameter, public :: GPR_ERR_INVALID_ARG  =  -2
  integer(c_int), parameter, public :: GPR_ERR_NOT_TRAINED  =  -3
  integer(c_int), parameter, public :: GPR_ERR_ALLOC        =  -4
  integer(c_int), parameter, public :: GPR_ERR_CHOLESKY     =  -5
  integer(c_int), parameter, public :: GPR_ERR_OPTIMIZER    =  -6
  integer(c_int), parameter, public :: GPR_ERR_NOT_CONVERGED = -7
  integer(c_int), parameter, public :: GPR_ERR_SIZE_LIMIT   =  -8
  integer(c_int), parameter, public :: GPR_ERR_ORACLE       =  -9
  integer(c_int), parameter, public :: GPR_ERR_UNSUPPORTED  = -10
  integer(c_int), parameter, public :: GPR_ERR_ABI          = -11
  integer(c_int), parameter, public :: GPR_ERR_OUT_OF_SUPPORT = -12
  integer(c_int), parameter, public :: GPR_ERR_UNIT_MISMATCH = -13
  integer(c_int), parameter, public :: GPR_ERR_INTERNAL     = -99

  !> C ABI version this module was written against (gpridge_c.h).
  integer(c_int), parameter, public :: GPR_C_ABI_MAJOR = 2
  integer(c_int), parameter, public :: GPR_C_ABI_MINOR = 1

  ! Why a dimer search stopped (gpr_dimer_stop_t)
  integer(c_int), parameter, public :: GPR_DIMER_STOP_UNSPECIFIED            = 0
  integer(c_int), parameter, public :: GPR_DIMER_STOP_FORCE_CONVERGED        = 1
  integer(c_int), parameter, public :: GPR_DIMER_STOP_MEASURED_NON_DESCENT   = 2
  integer(c_int), parameter, public :: GPR_DIMER_STOP_DEGENERATE_PROBE       = 3
  integer(c_int), parameter, public :: GPR_DIMER_STOP_UNINFORMATIVE_ROTATION = 4
  integer(c_int), parameter, public :: GPR_DIMER_STOP_ALIGNMENT_LOSS         = 5
  integer(c_int), parameter, public :: GPR_DIMER_STOP_ITERATION_BUDGET       = 6
  integer(c_int), parameter, public :: GPR_DIMER_STOP_INTERATOMIC_COLLAPSE   = 7
  integer(c_int), parameter, public :: GPR_DIMER_STOP_INVALID_ATOMS          = 8
  integer(c_int), parameter, public :: GPR_DIMER_STOP_ORACLE_BUDGET          = 9
  integer(c_int), parameter, public :: GPR_DIMER_STOP_INVALID_PARAMETERS     = 10
  integer(c_int), parameter, public :: GPR_DIMER_STOP_MEASURED_INDEX_ZERO    = 11
  integer(c_int), parameter, public :: GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP = 12

  ! How a NEB converged (gpr_neb_status_t)
  integer(c_int), parameter, public :: GPR_NEB_NOT_CONVERGED     = 0
  integer(c_int), parameter, public :: GPR_NEB_FORCE_TOLERANCE   = 1
  integer(c_int), parameter, public :: GPR_NEB_MODEL_NOISE_FLOOR = 2

  ! Unit tags of the derivative primitives (gpr_energy_unit_t,
  ! gpr_length_unit_t, ABI 1.20). Labels only; nothing is converted.
  integer(c_int), parameter, public :: GPR_ENERGY_UNIT_NATIVE       = 0
  integer(c_int), parameter, public :: GPR_ENERGY_UNIT_EV           = 1
  integer(c_int), parameter, public :: GPR_ENERGY_UNIT_HARTREE      = 2
  integer(c_int), parameter, public :: GPR_ENERGY_UNIT_KCAL_PER_MOL = 3
  integer(c_int), parameter, public :: GPR_ENERGY_UNIT_KJ_PER_MOL   = 4
  integer(c_int), parameter, public :: GPR_LENGTH_UNIT_NATIVE    = 0
  integer(c_int), parameter, public :: GPR_LENGTH_UNIT_ANGSTROM  = 1
  integer(c_int), parameter, public :: GPR_LENGTH_UNIT_BOHR      = 2
  integer(c_int), parameter, public :: GPR_LENGTH_UNIT_NANOMETER = 3

  ! Harmonic prefactors (gpr_htst_*_t, ABI 1.20)
  integer(c_int), parameter, public :: GPR_HTST_REFINED   = 0
  integer(c_int), parameter, public :: GPR_HTST_MEASURED  = 1
  integer(c_int), parameter, public :: GPR_HTST_SURROGATE = 2
  integer(c_int), parameter, public :: GPR_HTST_MINIMUM = 0
  integer(c_int), parameter, public :: GPR_HTST_SADDLE  = 1
  integer(c_int), parameter, public :: GPR_HTST_OK            = 0
  integer(c_int), parameter, public :: GPR_HTST_NOT_CONVERGED = 1
  integer(c_int), parameter, public :: GPR_HTST_WRONG_INDEX   = 2
  integer(c_int), parameter, public :: GPR_HTST_UNAVAILABLE   = 3
  integer(c_int), parameter, public :: GPR_HTST_SOURCE_REFINED     = 0
  integer(c_int), parameter, public :: GPR_HTST_SOURCE_MEASURED    = 1
  integer(c_int), parameter, public :: GPR_HTST_SOURCE_STENCIL     = 2
  integer(c_int), parameter, public :: GPR_HTST_SOURCE_SURROGATE   = 3
  integer(c_int), parameter, public :: GPR_HTST_SOURCE_CONDITIONED = 4
  integer(c_int), parameter, public :: GPR_HTST_REACTANT   = 0
  integer(c_int), parameter, public :: GPR_HTST_TRANSITION = 1
  integer(c_int), parameter, public :: GPR_HTST_PRODUCT    = 2
  !> sqrt(eV / (Angstrom^2 amu)) in rad/s.
  real(c_double), parameter, public :: GPR_HTST_OMEGA_EV_ANGSTROM_AMU = &
      9.82269385d13

  ! =====================================================================
  ! Enum values
  ! =====================================================================

  ! Model type enumerators
  integer(c_int), parameter, public :: GPR_MODEL_GP = 0
  integer(c_int), parameter, public :: GPR_MODEL_TP = 1

  ! Optimization algorithms
  integer(c_int), parameter, public :: GPR_OPT_SCG        = 0
  integer(c_int), parameter, public :: GPR_OPT_FACTORIZED = 2

  ! Posterior solver on ModelConfig%use_hssvd_backend. Zero keeps HS-SVD.
  integer(c_int), parameter, public :: GPR_HSSVD_BACKEND_DEFAULT  = 0
  integer(c_int), parameter, public :: GPR_HSSVD_BACKEND_HSSVD    = 1
  integer(c_int), parameter, public :: GPR_HSSVD_BACKEND_CHOLESKY = 2

  ! NEB modes (gpr_neb_mode_t)
  integer(c_int), parameter, public :: GPR_NEB_STANDARD = 0
  integer(c_int), parameter, public :: GPR_NEB_AIE      = 1
  integer(c_int), parameter, public :: GPR_NEB_OIE      = 2
  integer(c_int), parameter, public :: GPR_NEB_GP_AIE   = 3
  integer(c_int), parameter, public :: GPR_NEB_GP_OIE   = 4
  integer(c_int), parameter, public :: GPR_NEB_GP_LOCAL = 5

  ! Acquisition strategies (gpr_acquisition_t)
  integer(c_int), parameter, public :: GPR_ACQ_MAX_VARIANCE     = 0
  integer(c_int), parameter, public :: GPR_ACQ_MAX_FORCE        = 1
  integer(c_int), parameter, public :: GPR_ACQ_UCB              = 2
  integer(c_int), parameter, public :: GPR_ACQ_THOMPSON         = 3
  integer(c_int), parameter, public :: GPR_ACQ_IMSPE            = 4
  integer(c_int), parameter, public :: GPR_ACQ_EI               = 5
  integer(c_int), parameter, public :: GPR_ACQ_PRIORITY_CASCADE = 6
  integer(c_int), parameter, public :: GPR_ACQ_TPE              = 7
  integer(c_int), parameter, public :: GPR_ACQ_PSBAX            = 8

  ! Convergence norms
  integer(c_int), parameter, public :: GPR_NORM_L2       = 0
  integer(c_int), parameter, public :: GPR_NORM_LINF     = 1
  integer(c_int), parameter, public :: GPR_NORM_MAX_ATOM = 2

  ! Uncertainty modes (gpr_uncertainty_mode_t)
  integer(c_int), parameter, public :: GPR_UQ_MAP           = 0
  integer(c_int), parameter, public :: GPR_UQ_BMA           = 1
  integer(c_int), parameter, public :: GPR_UQ_LAPLACE       = 2
  integer(c_int), parameter, public :: GPR_UQ_EB            = 3
  integer(c_int), parameter, public :: GPR_UQ_SVGD          = 4
  integer(c_int), parameter, public :: GPR_UQ_LAPLACE_SLICE = 5

  ! Hyperparameter optimiser / objective
  integer(c_int), parameter, public :: GPR_HOPT_SCG  = 0
  integer(c_int), parameter, public :: GPR_HOPT_INLA = 1
  integer(c_int), parameter, public :: GPR_HOPT_MAP_LBFGS = 2
  integer(c_int), parameter, public :: GPR_HOPT_RGMIN_SCG = 3
  integer(c_int), parameter, public :: GPR_HOPT_RGMIN_OPT = 4
  integer(c_int), parameter, public :: GPR_HOBJ_NLML = 0
  integer(c_int), parameter, public :: GPR_HOBJ_LOO  = 1

  ! Trust distance metric (gpr_distance_metric_t)
  integer(c_int), parameter, public :: GPR_DIST_MAX_1D_LOG = 0
  integer(c_int), parameter, public :: GPR_DIST_RMSD       = 1
  integer(c_int), parameter, public :: GPR_DIST_EMD        = 2

  ! Scalar GP / Bayesian quadrature (ABI 1.17)
  integer(c_int), parameter, public :: GPR_BQ_KERNEL_SE                 = 0
  integer(c_int), parameter, public :: GPR_BQ_KERNEL_MATERN32_PRODUCT   = 1
  integer(c_int), parameter, public :: GPR_BQ_KERNEL_MATERN52_PRODUCT   = 2
  integer(c_int), parameter, public :: GPR_BQ_KERNEL_MATERN32_ISOTROPIC = 3
  integer(c_int), parameter, public :: GPR_BQ_KERNEL_MATERN52_ISOTROPIC = 4
  integer(c_int), parameter, public :: GPR_BQ_HYPER_FIXED        = 0
  integer(c_int), parameter, public :: GPR_BQ_HYPER_ML           = 1
  integer(c_int), parameter, public :: GPR_BQ_HYPER_MAP          = 2
  integer(c_int), parameter, public :: GPR_BQ_HYPER_TP_MARGINAL  = 3
  integer(c_int), parameter, public :: GPR_BQ_HYPER_MARGINALIZED = 4
  integer(c_int), parameter, public :: GPR_BQ_MEASURE_LEBESGUE_BOX = 0
  integer(c_int), parameter, public :: GPR_BQ_MEASURE_UNIFORM_BOX = 1
  integer(c_int), parameter, public :: GPR_BQ_MEASURE_GAUSSIAN = 2
  integer(c_int), parameter, public :: GPR_BQ_BASIS_FOLLOW_CONFIG = -1
  integer(c_int), parameter, public :: GPR_BQ_BASIS_NONE = 0
  integer(c_int), parameter, public :: GPR_BQ_BASIS_CONSTANT = 1
  integer(c_int), parameter, public :: GPR_BQ_BASIS_AFFINE = 2
  integer(c_int), parameter, public :: GPR_PSEARCH_AXIS_LINEAR = 0
  integer(c_int), parameter, public :: GPR_PSEARCH_AXIS_LOG = 1
  integer(c_int), parameter, public :: GPR_PSEARCH_AXIS_INTEGER = 2

  type, public, bind(C) :: BQConfig
    integer(c_int) :: dimension
    integer(c_int) :: kernel
    integer(c_int) :: ard
    integer(c_int) :: hyper_mode
    real(c_double) :: magn_sigma2
    real(c_double) :: lengthscale
    real(c_double) :: extra_sigma2
    integer(c_int) :: optimize_extra_sigma2
    real(c_double) :: jitter_sigma2
    real(c_double) :: kappa_max
    integer(c_int) :: use_prior_mean
    real(c_double) :: ls_prior_mu
    real(c_double) :: ls_prior_s2
    real(c_double) :: ls_prior_nu
    real(c_double) :: tp_hyperprior_a
    real(c_double) :: tp_hyperprior_b
    integer(c_int) :: quad_nodes
    integer(c_int) :: gl_max_panels
    integer(c_int) :: max_iter
    real(c_double) :: tol_func
    real(c_double) :: tol_sol
    integer(c_int) :: report_level
    integer(c_int) :: interpolate_candidate_noise
  end type

  type, public, bind(C) :: BQIntegralReport
    real(c_double) :: mean
    real(c_double) :: variance
    real(c_double) :: std_dev
    real(c_double) :: prior_integral_variance
    real(c_double) :: explained_variance
    real(c_double) :: mean_shift_variance
    real(c_double) :: aleatoric_variance
    real(c_double) :: epistemic_variance
    real(c_double) :: hyperparameter_variance
    real(c_double) :: loo_calibration_scale
    real(c_double) :: tp_variance_scale
    real(c_double) :: condition_number
    real(c_double) :: effective_nugget
    integer(c_int) :: quadrature_models
  end type

  type, public, bind(C) :: BQUncertainty
    real(c_double) :: mean
    real(c_double) :: variance
    real(c_double) :: gp_variance
    real(c_double) :: observation_noise_variance
    real(c_double) :: hyperparameter_variance
    real(c_double) :: numerical_abs_tolerance
    real(c_double) :: loo_predictive_scale
    real(c_double) :: variance_model
    real(c_double) :: measure_mass
    integer(c_int) :: quadrature_models
  end type

  !> gpr_fes_config_t (ABI 1.23). fes_config_defaults() fills it.
  type, public, bind(C) :: FESConfig
    integer(c_size_t) :: struct_size = 0
    integer(c_int) :: kernel = 0
    integer(c_int) :: ard = 0
  end type

  !> gpr_fes_rate_config_t (ABI 1.23). fes_rate_config_defaults() fills it;
  !> beta must then be set.
  type, public, bind(C) :: FESRateConfig
    integer(c_size_t) :: struct_size = 0
    integer(c_int) :: posterior_samples = 0
    integer(c_int64_t) :: seed = 0
    real(c_double) :: beta = 0.0_c_double
    real(c_double) :: credible_mass = 0.0_c_double
    real(c_double) :: saddle_tolerance = 0.0_c_double
  end type

  !> gpr_fes_rate_report_t (ABI 1.23).
  type, public, bind(C) :: FESRateReport
    integer(c_size_t) :: struct_size = 0
    real(c_double) :: barrier_mean = 0.0_c_double
    real(c_double) :: barrier_std = 0.0_c_double
    real(c_double) :: barrier_lower = 0.0_c_double
    real(c_double) :: barrier_upper = 0.0_c_double
    real(c_double) :: prefactor_mean = 0.0_c_double
    real(c_double) :: prefactor_std = 0.0_c_double
    real(c_double) :: rate_mean = 0.0_c_double
    real(c_double) :: rate_std = 0.0_c_double
    real(c_double) :: rate_lower = 0.0_c_double
    real(c_double) :: rate_upper = 0.0_c_double
    integer(c_int) :: samples_requested = 0
    integer(c_int) :: samples_accepted = 0
    real(c_double) :: saddle_gradient_norm = 0.0_c_double
  end type

  ! =====================================================================
  ! C API bindings (private)
  ! =====================================================================
  public :: c_gpr_bq_config_defaults, c_gpr_bq_create, c_gpr_bq_destroy
  public :: c_gpr_bq_reset, c_gpr_bq_dimension, c_gpr_bq_n_observations
  public :: c_gpr_bq_n_lengthscales, c_gpr_bq_train_checked
  public :: c_gpr_bq_train_bounded_checked
  public :: c_gpr_bq_append_checked, c_gpr_bq_fit_hyperparameters_checked
  public :: c_gpr_bq_get_lengthscales_checked, c_gpr_bq_set_lengthscales_checked
  public :: c_gpr_bq_get_magn_sigma2, c_gpr_bq_set_magn_sigma2
  public :: c_gpr_bq_get_extra_sigma2, c_gpr_bq_set_extra_sigma2
  public :: c_gpr_bq_predict_batch_checked, c_gpr_bq_kernel_mean_checked
  public :: c_gpr_bq_kernel_double_integral_checked, c_gpr_bq_integrate_checked
  public :: c_gpr_bq_integrate_report_checked
  public :: c_gpr_bq_integrate_measure_checked
  public :: c_gpr_bq_integrate_uncertainty_checked
  public :: c_gpr_bq_set_basis, c_gpr_bq_get_basis
  public :: c_gpr_bq_integrate_cumulative_checked
  public :: c_gpr_bq_sample_cumulative_checked
  public :: c_gpr_bq_candidate_variance_reduction_checked
  public :: c_gpr_bq_select_batch_candidates_checked
  public :: c_gpr_bq_calibrate_loo_checked, c_gpr_bq_calibrate_loo_scores_checked
  public :: c_gpr_fes_config_init, c_gpr_fes_rate_config_init
  public :: c_gpr_fes_create, c_gpr_fes_destroy, c_gpr_fes_dimension
  public :: c_gpr_fes_n_observations, c_gpr_fes_noise_from_weights_checked
  public :: c_gpr_fes_train_checked, c_gpr_fes_predict_batch_checked
  public :: c_gpr_fes_rate_path_checked
  public :: c_gpr_sgp_create, c_gpr_sgp_destroy, c_gpr_sgp_n_observations
  public :: c_gpr_sgp_set_kernel, c_gpr_sgp_set_mean_basis
  public :: c_gpr_sgp_set_hyperparameters_checked
  public :: c_gpr_sgp_get_hyperparameters_checked
  public :: c_gpr_sgp_observe_checked, c_gpr_sgp_fit_checked
  public :: c_gpr_sgp_predict_checked, c_gpr_sgp_noise_reduction_checked
  public :: c_gpr_hgp_create, c_gpr_hgp_destroy, c_gpr_hgp_n_observations
  public :: c_gpr_hgp_get_hyperparameters_checked, c_gpr_hgp_observe_checked
  public :: c_gpr_hgp_fit_checked, c_gpr_hgp_predict_checked
  public :: c_gpr_psearch_create, c_gpr_psearch_destroy
  public :: c_gpr_psearch_set_allowed_values_checked
  public :: c_gpr_psearch_observe_checked, c_gpr_psearch_propose_checked
  public :: c_gpr_psearch_best_checked
  interface
    ! Version
    type(c_ptr) function c_gpr_version() bind(C, name='gpr_version')
      import :: c_ptr
    end function

    function c_gpr_last_error() bind(C, name='gpr_last_error_message') result(p)
      import :: c_ptr
      type(c_ptr) :: p
    end function

    ! Atoms
    type(c_ptr) function c_gpr_atoms_create_simple(n_atoms) &
        bind(C, name='gpr_atoms_create_simple')
      import :: c_ptr, c_int
      integer(c_int), value :: n_atoms
    end function

    subroutine c_gpr_atoms_destroy(atoms) bind(C, name='gpr_atoms_destroy')
      import :: c_ptr
      type(c_ptr), value :: atoms
    end subroutine

    integer(c_int) function c_gpr_atoms_n_moving(atoms) &
        bind(C, name='gpr_atoms_n_moving')
      import :: c_ptr, c_int
      type(c_ptr), value :: atoms
    end function

    integer(c_int) function c_gpr_atoms_n_pairtypes(atoms) &
        bind(C, name='gpr_atoms_n_pairtypes')
      import :: c_ptr, c_int
      type(c_ptr), value :: atoms
    end function

    ! Model
    type(c_ptr) function c_gpr_model_create(model_type) &
        bind(C, name='gpr_model_create')
      import :: c_ptr, c_int
      integer(c_int), value :: model_type
    end function

    subroutine c_gpr_model_destroy(model) bind(C, name='gpr_model_destroy')
      import :: c_ptr
      type(c_ptr), value :: model
    end subroutine

    integer(c_int) function c_gpr_model_init(model, config, atoms) &
        bind(C, name='gpr_model_init')
      import :: c_ptr, c_int
      type(c_ptr), value :: model
      type(*), intent(in) :: config  ! gpr_model_config_t
      type(c_ptr), value :: atoms
    end function

    ! Extent-checked entry points (ABI 1.11): every buffer comes with its
    ! length in doubles, and the C layer refuses a call that would pass it.
    integer(c_int) function c_gpr_model_train_checked(model, R, R_len, E, &
        E_len, G, G_len, n_obs, n_coords) &
        bind(C, name='gpr_model_train_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R(*)
      integer(c_size_t), value :: R_len
      real(c_double), intent(in) :: E(*)
      integer(c_size_t), value :: E_len
      real(c_double), intent(in) :: G(*)
      integer(c_size_t), value :: G_len
      integer(c_int), value :: n_obs, n_coords
    end function

    integer(c_int) function c_gpr_model_train_marginal_likelihood_checked( &
        model, R, R_len, E, E_len, G, G_len, n_obs, n_coords, report, &
        lengthscales, lengthscales_len) &
        bind(C, name='gpr_model_train_marginal_likelihood_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R(*), E(*), G(*)
      integer(c_size_t), value :: R_len, E_len, G_len
      integer(c_int), value :: n_obs, n_coords
      type(*) :: report
      real(c_double) :: lengthscales(*)
      integer(c_size_t), value :: lengthscales_len
    end function

    integer(c_int) function c_gpr_model_update_checked(model, R, R_len, E, &
        E_len, G, G_len, n_new, n_coords) &
        bind(C, name='gpr_model_update_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R(*)
      integer(c_size_t), value :: R_len
      real(c_double), intent(in) :: E(*)
      integer(c_size_t), value :: E_len
      real(c_double), intent(in) :: G(*)
      integer(c_size_t), value :: G_len
      integer(c_int), value :: n_new, n_coords
    end function

    integer(c_int) function c_gpr_model_append_fixed_checked(model, R, R_len, &
        E, E_len, G, G_len, n_new, n_coords) &
        bind(C, name='gpr_model_append_fixed_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R(*), E(*), G(*)
      integer(c_size_t), value :: R_len, E_len, G_len
      integer(c_int), value :: n_new, n_coords
    end function

    integer(c_int) function c_gpr_model_calibrate_forces_checked(model, R, &
        R_len, G, G_len, n_holdout, n_coords, nominal_probability, report) &
        bind(C, name='gpr_model_calibrate_forces_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R(*), G(*)
      integer(c_size_t), value :: R_len, G_len
      integer(c_int), value :: n_holdout, n_coords
      real(c_double), value :: nominal_probability
      type(*) :: report
    end function

    integer(c_int) function c_gpr_model_calibrate_loo_checked(model, &
        nominal_probability, report) &
        bind(C, name='gpr_model_calibrate_loo_checked')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), value :: nominal_probability
      type(*) :: report
    end function

    integer(c_int) function c_gpr_model_predict_checked(model, R_q, R_len, &
        E, G, G_len, n_coords) bind(C, name='gpr_model_predict_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      integer(c_size_t), value :: R_len
      real(c_double), intent(out) :: E
      real(c_double), intent(out) :: G(*)
      integer(c_size_t), value :: G_len
      integer(c_int), value :: n_coords
    end function

    integer(c_int) function c_gpr_model_predict_variance_checked(model, R_q, &
        R_len, vE, vG, vG_len, n_coords) &
        bind(C, name='gpr_model_predict_variance_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      integer(c_size_t), value :: R_len
      real(c_double), intent(out) :: vE
      real(c_double), intent(out) :: vG(*)
      integer(c_size_t), value :: vG_len
      integer(c_int), value :: n_coords
    end function

    integer(c_int) function c_gpr_model_n_lengthscales(model) &
        bind(C, name='gpr_model_n_lengthscales')
      import :: c_ptr, c_int
      type(c_ptr), value :: model
    end function

    integer(c_int) function c_gpr_model_get_lengthscales(model, out) &
        bind(C, name='gpr_model_get_lengthscales')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(out) :: out(*)
    end function

    integer(c_int) function c_gpr_model_set_lengthscales(model, values, n) &
        bind(C, name='gpr_model_set_lengthscales')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(in) :: values(*)
      integer(c_int), value :: n
    end function

    integer(c_int) function c_gpr_model_get_magn_sigma2(model, out) &
        bind(C, name='gpr_model_get_magn_sigma2')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(out) :: out
    end function

    integer(c_int) function c_gpr_model_set_magn_sigma2(model, val) &
        bind(C, name='gpr_model_set_magn_sigma2')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), value :: val
    end function

    integer(c_int) function c_gpr_model_get_sigma2(model, out) &
        bind(C, name='gpr_model_get_sigma2')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(out) :: out
    end function

    integer(c_int) function c_gpr_model_get_jitter(model, out) &
        bind(C, name='gpr_model_get_jitter')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double) :: out
    end function

    integer(c_int) function c_gpr_model_set_hssvd_backend(model, enabled) &
        bind(C, name='gpr_model_set_hssvd_backend')
      import :: c_ptr, c_int
      type(c_ptr), value :: model
      integer(c_int), value :: enabled
    end function

    integer(c_int) function c_gpr_model_get_hssvd_backend(model, out) &
        bind(C, name='gpr_model_get_hssvd_backend')
      import :: c_ptr, c_int
      type(c_ptr), value :: model
      integer(c_int) :: out
    end function

    ! No INTENT: an error leaves the caller buffer unchanged, and a long
    ! buffer keeps its unused tail. INTENT(OUT) would undefine both.
    integer(c_int) function c_gpr_model_get_alpha(model, out, n) &
        bind(C, name='gpr_model_get_alpha')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double) :: out(*)
      integer(c_int), value :: n
    end function

    integer(c_int) function c_gpr_model_set_sigma2(model, val) &
        bind(C, name='gpr_model_set_sigma2')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), value :: val
    end function

    integer(c_int) function c_gpr_model_n_observations(model) &
        bind(C, name='gpr_model_n_observations')
      import :: c_ptr, c_int
      type(c_ptr), value :: model
    end function

    integer(c_int) function c_gpr_model_tp_prefactor(model, out) &
        bind(C, name='gpr_model_tp_prefactor')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(out) :: out
    end function

    ! NEB result queries
    integer(c_int) function c_gpr_neb_result_converged(r) &
        bind(C, name='gpr_neb_result_converged')
      import :: c_ptr, c_int
      type(c_ptr), value :: r
    end function

    integer(c_int) function c_gpr_neb_result_oracle_calls(r) &
        bind(C, name='gpr_neb_result_oracle_calls')
      import :: c_ptr, c_int
      type(c_ptr), value :: r
    end function

    real(c_double) function c_gpr_neb_result_barrier(r) &
        bind(C, name='gpr_neb_result_barrier')
      import :: c_ptr, c_double
      type(c_ptr), value :: r
    end function

    integer(c_int) function c_gpr_neb_result_n_images(r) &
        bind(C, name='gpr_neb_result_n_images')
      import :: c_ptr, c_int
      type(c_ptr), value :: r
    end function

    integer(c_int) function c_gpr_neb_result_image_energy(r, idx, out) &
        bind(C, name='gpr_neb_result_image_energy')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: r
      integer(c_int), value :: idx
      real(c_double), intent(out) :: out
    end function

    integer(c_int) function c_gpr_neb_result_image_positions(r, idx, out, nc) &
        bind(C, name='gpr_neb_result_image_positions')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: r
      integer(c_int), value :: idx, nc
      real(c_double), intent(out) :: out(*)
    end function

    subroutine c_gpr_neb_result_destroy(r) &
        bind(C, name='gpr_neb_result_destroy')
      import :: c_ptr
      type(c_ptr), value :: r
    end subroutine

    ! The dimer, NEB and minimizer entry points are bound below the config
    ! types, so their interfaces carry the interoperable types.

    ! Potentials
    integer(c_int) function c_gpr_potential_lj(x, n, eps, sigma, E, G) &
        bind(C, name='gpr_potential_lj')
      import :: c_int, c_double
      real(c_double), intent(in) :: x(*)
      integer(c_int), value :: n
      real(c_double), value :: eps, sigma
      real(c_double), intent(out) :: E
      real(c_double), intent(out) :: G(*)
    end function

    integer(c_int) function c_gpr_potential_muller_brown(xy, E, G) &
        bind(C, name='gpr_potential_muller_brown')
      import :: c_int, c_double
      real(c_double), intent(in) :: xy(2)
      real(c_double), intent(out) :: E, G(2)
    end function

    integer(c_int) function c_gpr_potential_leps(r, E, G) &
        bind(C, name='gpr_potential_leps')
      import :: c_int, c_double
      real(c_double), intent(in) :: r(2)
      real(c_double), intent(out) :: E, G(2)
    end function

    ! Oracle adapters
    subroutine c_gpr_oracle_muller_brown(nc, pos, E, G, ud) &
        bind(C, name='gpr_oracle_muller_brown')
      import :: c_int, c_double, c_ptr
      integer(c_int), value :: nc
      real(c_double), intent(in) :: pos(*)
      real(c_double), intent(out) :: E
      real(c_double), intent(out) :: G(*)
      type(c_ptr), value :: ud
    end subroutine

    subroutine c_gpr_oracle_leps(nc, pos, E, G, ud) &
        bind(C, name='gpr_oracle_leps')
      import :: c_int, c_double, c_ptr
      integer(c_int), value :: nc
      real(c_double), intent(in) :: pos(*)
      real(c_double), intent(out) :: E
      real(c_double), intent(out) :: G(*)
      type(c_ptr), value :: ud
    end subroutine

    function c_gpr_bq_config_defaults() bind(C, name='gpr_bq_config_defaults') result(config)
      import :: BQConfig
      type(BQConfig) :: config
    end function

    type(c_ptr) function c_gpr_bq_create(config) bind(C, name='gpr_bq_create')
      import :: c_ptr, BQConfig
      type(BQConfig), intent(in) :: config
    end function

    subroutine c_gpr_bq_destroy(bq) bind(C, name='gpr_bq_destroy')
      import :: c_ptr
      type(c_ptr), value :: bq
    end subroutine

    integer(c_int) function c_gpr_bq_reset(bq, config) bind(C, name='gpr_bq_reset')
      import :: c_ptr, c_int, BQConfig
      type(c_ptr), value :: bq
      type(BQConfig), intent(in) :: config
    end function

    integer(c_int) function c_gpr_bq_dimension(bq) bind(C, name='gpr_bq_dimension')
      import :: c_ptr, c_int
      type(c_ptr), value :: bq
    end function

    integer(c_int) function c_gpr_bq_n_observations(bq) bind(C, name='gpr_bq_n_observations')
      import :: c_ptr, c_int
      type(c_ptr), value :: bq
    end function

    integer(c_int) function c_gpr_bq_n_lengthscales(bq) bind(C, name='gpr_bq_n_lengthscales')
      import :: c_ptr, c_int
      type(c_ptr), value :: bq
    end function

    integer(c_int) function c_gpr_bq_train_checked(bq, X, X_len, y, y_len, noise, noise_len, n, d) &
        bind(C, name='gpr_bq_train_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      real(c_double), intent(in) :: X(*), y(*), noise(*)
      integer(c_size_t), value :: X_len, y_len, noise_len
      integer(c_int), value :: n, d
    end function

    integer(c_int) function c_gpr_bq_train_bounded_checked(bq, X, X_len, y, &
        y_len, noise, noise_len, lower, lower_len, upper, upper_len, n, d) &
        bind(C, name='gpr_bq_train_bounded_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      real(c_double), intent(in) :: X(*), y(*), noise(*), lower(*), upper(*)
      integer(c_size_t), value :: X_len, y_len, noise_len, lower_len, upper_len
      integer(c_int), value :: n, d
    end function

    integer(c_int) function c_gpr_bq_append_checked(bq, X, X_len, y, y_len, noise, noise_len, n, d, refit) &
        bind(C, name='gpr_bq_append_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      real(c_double), intent(in) :: X(*), y(*), noise(*)
      integer(c_size_t), value :: X_len, y_len, noise_len
      integer(c_int), value :: n, d, refit
    end function

    integer(c_int) function c_gpr_bq_fit_hyperparameters_checked(bq, mode, report, ls, nls) &
        bind(C, name='gpr_bq_fit_hyperparameters_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      integer(c_int), value :: mode
      type(*) :: report
      real(c_double) :: ls(*)
      integer(c_size_t), value :: nls
    end function

    integer(c_int) function c_gpr_bq_get_lengthscales_checked(bq, out, n) &
        bind(C, name='gpr_bq_get_lengthscales_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      real(c_double) :: out(*)
      integer(c_size_t), value :: n
    end function

    integer(c_int) function c_gpr_bq_set_lengthscales_checked(bq, values, n) &
        bind(C, name='gpr_bq_set_lengthscales_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      real(c_double), intent(in) :: values(*)
      integer(c_size_t), value :: n
    end function

    integer(c_int) function c_gpr_bq_get_magn_sigma2(bq, out) bind(C, name='gpr_bq_get_magn_sigma2')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: bq
      real(c_double) :: out
    end function

    integer(c_int) function c_gpr_bq_set_magn_sigma2(bq, value) bind(C, name='gpr_bq_set_magn_sigma2')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: bq
      real(c_double), value :: value
    end function

    integer(c_int) function c_gpr_bq_get_extra_sigma2(bq, out) bind(C, name='gpr_bq_get_extra_sigma2')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: bq
      real(c_double) :: out
    end function

    integer(c_int) function c_gpr_bq_set_extra_sigma2(bq, value) bind(C, name='gpr_bq_set_extra_sigma2')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: bq
      real(c_double), value :: value
    end function

    integer(c_int) function c_gpr_bq_predict_batch_checked(bq, X, X_len, mean, mean_len, var, var_len, n, d) &
        bind(C, name='gpr_bq_predict_batch_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      real(c_double), intent(in) :: X(*)
      real(c_double) :: mean(*), var(*)
      integer(c_size_t), value :: X_len, mean_len, var_len
      integer(c_int), value :: n, d
    end function

    integer(c_int) function c_gpr_bq_kernel_mean_checked(bq, lower, nl, upper, nu, X, nx, n, d, z, nz) &
        bind(C, name='gpr_bq_kernel_mean_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      real(c_double), intent(in) :: lower(*), upper(*), X(*)
      real(c_double) :: z(*)
      integer(c_size_t), value :: nl, nu, nx, nz
      integer(c_int), value :: n, d
    end function

    integer(c_int) function c_gpr_bq_kernel_double_integral_checked(bq, lower, nl, upper, nu, d, omega) &
        bind(C, name='gpr_bq_kernel_double_integral_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      real(c_double), intent(in) :: lower(*), upper(*)
      integer(c_size_t), value :: nl, nu
      integer(c_int), value :: d
      real(c_double) :: omega
    end function

    integer(c_int) function c_gpr_bq_integrate_checked(bq, lower, nl, upper, nu, d, mean, var) &
        bind(C, name='gpr_bq_integrate_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      real(c_double), intent(in) :: lower(*), upper(*)
      integer(c_size_t), value :: nl, nu
      integer(c_int), value :: d
      real(c_double) :: mean, var
    end function

    integer(c_int) function c_gpr_bq_integrate_report_checked(bq, lower, nl, upper, nu, d, report) &
        bind(C, name='gpr_bq_integrate_report_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      real(c_double), intent(in) :: lower(*), upper(*)
      integer(c_size_t), value :: nl, nu
      integer(c_int), value :: d
      type(*) :: report
    end function

    integer(c_int) function c_gpr_bq_integrate_measure_checked(bq, kind, &
        lower, nl, upper, nu, mean, nm, cov, nc, d, mout, vout, mass) &
        bind(C, name='gpr_bq_integrate_measure_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      integer(c_int), value :: kind, d
      real(c_double), intent(in) :: lower(*), upper(*), mean(*), cov(*)
      integer(c_size_t), value :: nl, nu, nm, nc
      real(c_double) :: mout, vout, mass
    end function

    integer(c_int) function c_gpr_bq_integrate_uncertainty_checked(bq, kind, &
        lower, nl, upper, nu, mean, nm, cov, nc, d, report) &
        bind(C, name='gpr_bq_integrate_uncertainty_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      integer(c_int), value :: kind, d
      real(c_double), intent(in) :: lower(*), upper(*), mean(*), cov(*)
      integer(c_size_t), value :: nl, nu, nm, nc
      type(*) :: report
    end function

    integer(c_int) function c_gpr_bq_set_basis(bq, basis) bind(C, name='gpr_bq_set_basis')
      import :: c_ptr, c_int
      type(c_ptr), value :: bq
      integer(c_int), value :: basis
    end function

    integer(c_int) function c_gpr_bq_get_basis(bq, basis) bind(C, name='gpr_bq_get_basis')
      import :: c_ptr, c_int
      type(c_ptr), value :: bq
      integer(c_int) :: basis
    end function

    integer(c_int) function c_gpr_bq_integrate_cumulative_checked(bq, lower, nl, upper, nu, nlim, d, mean, nm, cov, nc) &
        bind(C, name='gpr_bq_integrate_cumulative_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      real(c_double), intent(in) :: lower(*), upper(*)
      real(c_double) :: mean(*), cov(*)
      integer(c_size_t), value :: nl, nu, nm, nc
      integer(c_int), value :: nlim, d
    end function

    integer(c_int) function c_gpr_bq_sample_cumulative_checked(bq, lower, nl, upper, nu, nlim, d, ndraw, seed, draws, n) &
        bind(C, name='gpr_bq_sample_cumulative_checked')
      import :: c_ptr, c_int, c_double, c_size_t, c_int64_t
      type(c_ptr), value :: bq
      real(c_double), intent(in) :: lower(*), upper(*)
      integer(c_size_t), value :: nl, nu, n
      integer(c_int), value :: nlim, d, ndraw
      integer(c_int64_t), value :: seed
      real(c_double) :: draws(*)
    end function

    integer(c_int) function c_gpr_bq_candidate_variance_reduction_checked( &
        bq, lower, nl, upper, nu, X, nx, noise, nn, ncan, d, delta, nd) &
        bind(C, name='gpr_bq_candidate_variance_reduction_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      real(c_double), intent(in) :: lower(*), upper(*), X(*), noise(*)
      real(c_double) :: delta(*)
      integer(c_size_t), value :: nl, nu, nx, nn, nd
      integer(c_int), value :: ncan, d
    end function

    integer(c_int) function c_gpr_bq_select_batch_candidates_checked( &
        bq, lower, nl, upper, nu, X, nx, noise, nn, ncan, d, batch, &
        selected, ns, reduction, nr) &
        bind(C, name='gpr_bq_select_batch_candidates_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      real(c_double), intent(in) :: lower(*), upper(*), X(*), noise(*)
      integer(c_int) :: selected(*)
      real(c_double) :: reduction(*)
      integer(c_size_t), value :: nl, nu, nx, nn, ns, nr
      integer(c_int), value :: ncan, d, batch
    end function

    integer(c_int) function c_gpr_bq_calibrate_loo_checked(bq, probability, report) &
        bind(C, name='gpr_bq_calibrate_loo_checked')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: bq
      real(c_double), value :: probability
      type(*) :: report
    end function

    integer(c_int) function c_gpr_bq_calibrate_loo_scores_checked(bq, probability, report, scores, n) &
        bind(C, name='gpr_bq_calibrate_loo_scores_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: bq
      real(c_double), value :: probability
      type(*) :: report
      real(c_double) :: scores(*)
      integer(c_size_t), value :: n
    end function

    integer(c_int) function c_gpr_fes_config_init(out, out_size) &
        bind(C, name='gpr_fes_config_init')
      import :: c_int, c_size_t, FESConfig
      type(FESConfig), intent(inout) :: out
      integer(c_size_t), value :: out_size
    end function

    integer(c_int) function c_gpr_fes_rate_config_init(out, out_size) &
        bind(C, name='gpr_fes_rate_config_init')
      import :: c_int, c_size_t, FESRateConfig
      type(FESRateConfig), intent(inout) :: out
      integer(c_size_t), value :: out_size
    end function

    subroutine c_gpr_fes_destroy(fes) bind(C, name='gpr_fes_destroy')
      import :: c_ptr
      type(c_ptr), value :: fes
    end subroutine

    integer(c_int) function c_gpr_fes_dimension(fes) bind(C, name='gpr_fes_dimension')
      import :: c_ptr, c_int
      type(c_ptr), value :: fes
    end function

    integer(c_int) function c_gpr_fes_n_observations(fes) &
        bind(C, name='gpr_fes_n_observations')
      import :: c_ptr, c_int
      type(c_ptr), value :: fes
    end function

    integer(c_int) function c_gpr_fes_noise_from_weights_checked(weights, &
        weights_len, reference_variance, min_relative_weight, noise, &
        noise_len, n_obs) bind(C, name='gpr_fes_noise_from_weights_checked')
      import :: c_int, c_double, c_size_t
      real(c_double), intent(in) :: weights(*)
      integer(c_size_t), value :: weights_len
      real(c_double), value :: reference_variance, min_relative_weight
      real(c_double) :: noise(*)
      integer(c_size_t), value :: noise_len
      integer(c_int), value :: n_obs
    end function

    integer(c_int) function c_gpr_fes_train_checked(fes, s, s_len, F, F_len, &
        F_noise, F_noise_len, grad, grad_len, grad_noise, grad_noise_len, &
        present, present_len, n_obs, dimension) &
        bind(C, name='gpr_fes_train_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: fes
      real(c_double), intent(in) :: s(*), F(*)
      integer(c_size_t), value :: s_len, F_len
      type(c_ptr), value :: F_noise, grad, grad_noise, present
      integer(c_size_t), value :: F_noise_len, grad_len, grad_noise_len
      integer(c_size_t), value :: present_len
      integer(c_int), value :: n_obs, dimension
    end function

    integer(c_int) function c_gpr_fes_predict_batch_checked(fes, s, s_len, &
        F, F_len, grad, grad_len, var, var_len, n_queries, dimension) &
        bind(C, name='gpr_fes_predict_batch_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: fes
      real(c_double), intent(in) :: s(*)
      real(c_double) :: F(*)
      type(c_ptr), value :: grad, var
      integer(c_size_t), value :: s_len, F_len, grad_len, var_len
      integer(c_int), value :: n_queries, dimension
    end function

    integer(c_int) function c_gpr_fes_rate_path_checked(fes, path, path_len, &
        n_path, dimension, reactant_index, product_index, diffusion, &
        diffusion_len, config, report) &
        bind(C, name='gpr_fes_rate_path_checked')
      import :: c_ptr, c_int, c_double, c_size_t, FESRateConfig, FESRateReport
      type(c_ptr), value :: fes
      real(c_double), intent(in) :: path(*), diffusion(*)
      integer(c_size_t), value :: path_len, diffusion_len
      integer(c_int), value :: n_path, dimension, reactant_index, product_index
      type(FESRateConfig), intent(in) :: config
      type(FESRateReport), intent(inout) :: report
    end function

    ! Scalar surrogate and parameter search (ABI 1.26). An argument declared
    ! type(c_ptr) is optional in C: pass c_null_ptr with a zero length, or
    ! c_loc of a target array.
    type(c_ptr) function c_gpr_sgp_create(dimension, kernel) &
        bind(C, name='gpr_sgp_create')
      import :: c_ptr, c_int
      integer(c_int), value :: dimension, kernel
    end function

    subroutine c_gpr_sgp_destroy(sgp) bind(C, name='gpr_sgp_destroy')
      import :: c_ptr
      type(c_ptr), value :: sgp
    end subroutine

    integer(c_int) function c_gpr_sgp_n_observations(sgp) &
        bind(C, name='gpr_sgp_n_observations')
      import :: c_ptr, c_int
      type(c_ptr), value :: sgp
    end function

    integer(c_int) function c_gpr_sgp_set_kernel(sgp, kernel) &
        bind(C, name='gpr_sgp_set_kernel')
      import :: c_ptr, c_int
      type(c_ptr), value :: sgp
      integer(c_int), value :: kernel
    end function

    integer(c_int) function c_gpr_sgp_set_mean_basis(sgp, basis) &
        bind(C, name='gpr_sgp_set_mean_basis')
      import :: c_ptr, c_int
      type(c_ptr), value :: sgp
      integer(c_int), value :: basis
    end function

    integer(c_int) function c_gpr_sgp_set_hyperparameters_checked(sgp, &
        length_scales, length_scales_len, signal_variance, noise_variance) &
        bind(C, name='gpr_sgp_set_hyperparameters_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: sgp
      real(c_double), intent(in) :: length_scales(*)
      integer(c_size_t), value :: length_scales_len
      real(c_double), value :: signal_variance, noise_variance
    end function

    integer(c_int) function c_gpr_sgp_get_hyperparameters_checked(sgp, &
        length_scales, length_scales_len, signal_variance, noise_variance) &
        bind(C, name='gpr_sgp_get_hyperparameters_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: sgp
      real(c_double) :: length_scales(*)
      integer(c_size_t), value :: length_scales_len
      real(c_double) :: signal_variance, noise_variance
    end function

    integer(c_int) function c_gpr_sgp_observe_checked(sgp, X, X_len, y, &
        y_len, noise_var, noise_var_len, n_obs, n_dims) &
        bind(C, name='gpr_sgp_observe_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: sgp
      real(c_double), intent(in) :: X(*), y(*)
      type(c_ptr), value :: noise_var
      integer(c_size_t), value :: X_len, y_len, noise_var_len
      integer(c_int), value :: n_obs, n_dims
    end function

    integer(c_int) function c_gpr_sgp_fit_checked(sgp, optimize, n_starts, &
        log_marginal_likelihood) bind(C, name='gpr_sgp_fit_checked')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: sgp
      integer(c_int), value :: optimize, n_starts
      real(c_double) :: log_marginal_likelihood
    end function

    integer(c_int) function c_gpr_sgp_predict_checked(sgp, X, X_len, &
        n_queries, n_dims, query_noise_var, mean, mean_len, std, std_len) &
        bind(C, name='gpr_sgp_predict_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: sgp
      real(c_double), intent(in) :: X(*)
      integer(c_size_t), value :: X_len, mean_len, std_len
      integer(c_int), value :: n_queries, n_dims
      real(c_double), value :: query_noise_var
      real(c_double) :: mean(*)
      type(c_ptr), value :: std
    end function

    integer(c_int) function c_gpr_sgp_noise_reduction_checked(sgp, query, &
        query_len, reductions, reductions_len, gains_out, gains_len) &
        bind(C, name='gpr_sgp_noise_reduction_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: sgp
      real(c_double), intent(in) :: query(*), reductions(*)
      integer(c_size_t), value :: query_len, reductions_len, gains_len
      real(c_double) :: gains_out(*)
    end function

    ! Molecular surrogate trained on Hessians (ABI 1.30). Arrays are one
    ! geometry after another; H and the optional outputs are c_ptr so that
    ! c_null_ptr with length 0 can be passed.
    type(c_ptr) function c_gpr_hgp_create(atom_types, atom_types_len) &
        bind(C, name='gpr_hgp_create')
      import :: c_ptr, c_int, c_size_t
      integer(c_int), intent(in) :: atom_types(*)
      integer(c_size_t), value :: atom_types_len
    end function

    subroutine c_gpr_hgp_destroy(hgp) bind(C, name='gpr_hgp_destroy')
      import :: c_ptr
      type(c_ptr), value :: hgp
    end subroutine

    integer(c_int) function c_gpr_hgp_n_observations(hgp) &
        bind(C, name='gpr_hgp_n_observations')
      import :: c_ptr, c_int
      type(c_ptr), value :: hgp
    end function

    integer(c_int) function c_gpr_hgp_get_hyperparameters_checked(hgp, &
        length_scales, length_scales_len, n_length_scales, signal_variance) &
        bind(C, name='gpr_hgp_get_hyperparameters_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: hgp
      type(c_ptr), value :: length_scales
      integer(c_size_t), value :: length_scales_len
      integer(c_int), intent(out) :: n_length_scales
      real(c_double), intent(out) :: signal_variance
    end function

    integer(c_int) function c_gpr_hgp_observe_checked(hgp, X, X_len, E, &
        E_len, G, G_len, H, H_len, n_obs, n_coords, noise_energy, &
        noise_gradient, noise_hessian) bind(C, name='gpr_hgp_observe_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: hgp
      real(c_double), intent(in) :: X(*), E(*), G(*)
      type(c_ptr), value :: H
      integer(c_size_t), value :: X_len, E_len, G_len, H_len
      integer(c_int), value :: n_obs, n_coords
      real(c_double), value :: noise_energy, noise_gradient, noise_hessian
    end function

    integer(c_int) function c_gpr_hgp_fit_checked(hgp, optimize, &
        log_marginal_likelihood) bind(C, name='gpr_hgp_fit_checked')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: hgp
      integer(c_int), value :: optimize
      real(c_double), intent(out) :: log_marginal_likelihood
    end function

    integer(c_int) function c_gpr_hgp_predict_checked(hgp, X, X_len, &
        n_points, n_coords, E, E_len, G, G_len, H, H_len, E_std, E_std_len) &
        bind(C, name='gpr_hgp_predict_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: hgp
      real(c_double), intent(in) :: X(*)
      integer(c_int), value :: n_points, n_coords
      real(c_double) :: E(*)
      type(c_ptr), value :: G, H, E_std
      integer(c_size_t), value :: X_len, E_len, G_len, H_len, E_std_len
    end function

    type(c_ptr) function c_gpr_psearch_create(lower, lower_len, upper, &
        upper_len, axis_kind, axis_kind_len, dimension, kernel, noisy) &
        bind(C, name='gpr_psearch_create')
      import :: c_ptr, c_int, c_double, c_size_t
      real(c_double), intent(in) :: lower(*), upper(*)
      type(c_ptr), value :: axis_kind
      integer(c_size_t), value :: lower_len, upper_len, axis_kind_len
      integer(c_int), value :: dimension, kernel, noisy
    end function

    subroutine c_gpr_psearch_destroy(search) bind(C, name='gpr_psearch_destroy')
      import :: c_ptr
      type(c_ptr), value :: search
    end subroutine

    integer(c_int) function c_gpr_psearch_set_allowed_values_checked(search, &
        axis, values, values_len, categorical) &
        bind(C, name='gpr_psearch_set_allowed_values_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: search
      integer(c_int), value :: axis, categorical
      real(c_double), intent(in) :: values(*)
      integer(c_size_t), value :: values_len
    end function

    integer(c_int) function c_gpr_psearch_observe_checked(search, X, X_len, &
        y, y_len, noise_var, noise_var_len, constraint, constraint_len, &
        n_obs, n_dims) bind(C, name='gpr_psearch_observe_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: search
      real(c_double), intent(in) :: X(*), y(*)
      type(c_ptr), value :: noise_var, constraint
      integer(c_size_t), value :: X_len, y_len, noise_var_len, constraint_len
      integer(c_int), value :: n_obs, n_dims
    end function

    integer(c_int) function c_gpr_psearch_propose_checked(search, q, X, &
        X_len, n_dims, n_proposed) bind(C, name='gpr_psearch_propose_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: search
      integer(c_int), value :: q, n_dims
      real(c_double) :: X(*)
      integer(c_size_t), value :: X_len
      integer(c_int) :: n_proposed
    end function

    integer(c_int) function c_gpr_psearch_best_checked(search, x, x_len, &
        loss) bind(C, name='gpr_psearch_best_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: search
      real(c_double) :: x(*)
      integer(c_size_t), value :: x_len
      real(c_double) :: loss
    end function
  end interface

  ! =====================================================================
  ! Config types (Fortran derived types with defaults)
  ! =====================================================================

  !> GP/TP model configuration (gpr_model_config_t). The initializers
  !> are gpr_model_config_defaults(), which ModelConfig() returns.
  type, public, bind(C) :: ModelConfig
    real(c_double) :: sigma2 = 1.0d-4
    real(c_double) :: jitter_sigma2 = 1.0d-4
    real(c_double) :: magn_sigma2 = 0.0d0
    real(c_double) :: const_sigma2 = 0.0d0
    real(c_double) :: prior_mu = 0.0d0
    real(c_double) :: prior_nu = 20.0d0
    real(c_double) :: prior_s2 = 1.0d0
    integer(c_int) :: optim_alg = 0  ! GPR_OPT_SCG
    integer(c_int) :: max_iter = 400
    real(c_double) :: tol_func = 1.0d-3
    real(c_double) :: tol_sol = 1.0d-3
    integer(c_int) :: report_level = 0
    real(c_double) :: tp_hyperprior_a = 1.0d-20
    real(c_double) :: tp_hyperprior_b = 1.0d-20
    integer(c_int) :: use_zbl_prior_mean = 0
    integer(c_int) :: use_ff_prior_mean = 0
    integer(c_int) :: use_hssvd_backend = 1  ! GPR_HSSVD_BACKEND_HSSVD
  end type

  !> Result of a prior-free negative log marginal-likelihood fit (ABI 1.13).
  type, public, bind(C) :: MarginalLikelihoodReport
    real(c_double) :: objective
    real(c_double) :: log_determinant
    real(c_double) :: quadratic
    real(c_double) :: signal_variance
    real(c_double) :: noise_variance
    integer(c_int) :: n_lengthscales
    integer(c_int) :: optimizer_iterations
  end type

  !> Residual-calibration report shared by held-out force and LOO workflows.
  type, public, bind(C) :: CalibrationReport
    integer(c_size_t) :: components
    real(c_double) :: nominal_probability
    real(c_double) :: empirical_coverage
    real(c_double) :: calibrated_coverage
    real(c_double) :: posterior_variance_scale
    real(c_double) :: calibration_scale
    real(c_double) :: mean_standardized_residual
    real(c_double) :: rms_standardized_residual
    real(c_double) :: mean_log_predictive_density
  end type

  type, public, bind(C) :: BQLooReport
    type(CalibrationReport) :: summary
    integer(c_size_t) :: z_score_count
  end type

  !> Result of a Bayesian quadrature hyperparameter fit (ABI 1.17): the
  !> MarginalLikelihoodReport fields plus the number of failed trial points.
  type, public, bind(C) :: BQFitReport
    real(c_double) :: objective
    real(c_double) :: log_determinant
    real(c_double) :: quadratic
    real(c_double) :: signal_variance
    real(c_double) :: noise_variance
    integer(c_int) :: n_lengthscales
    integer(c_int) :: optimizer_iterations
    integer(c_int) :: failed_trials
  end type

  !> NEB search configuration. Field order matches gpr_neb_config_t;
  !> the initializers are gpr_neb_config_defaults(), which NEBConfig()
  !> returns.
  type, public, bind(C) :: NEBConfig
    integer(c_int) :: mode = 4  ! GPR_NEB_GP_OIE
    real(c_double) :: conv_tol = 0.05d0
    integer(c_int) :: max_outer_iter = 200
    integer(c_int) :: max_inner_iter = 100
    real(c_double) :: inner_step_size = 0.01d0
    real(c_double) :: spring_constant = 5.0d0
    integer(c_int) :: climbing_image = 1
    real(c_double) :: ci_activation_tol = 0.5d0
    integer(c_int) :: n_atoms = 0
    integer(c_int) :: use_idpp = 0
    integer(c_int) :: acquisition = 7  ! GPR_ACQ_TPE
    real(c_double) :: ucb_kappa = 1.0d0
    integer(c_int) :: evals_per_iter = 1
    integer(c_int) :: use_triplet = 0
    integer(c_int) :: seed = 42  ! unsigned in C, same width
    integer(c_int) :: verbose = 1
    integer(c_int) :: uncertainty_mode = 0  ! GPR_UQ_MAP
    integer(c_int) :: use_psis_laplace = 0
    integer(c_int) :: use_psis_deterministic = 1
    integer(c_int) :: use_delta_method = 0
    integer(c_int) :: use_zbl_prior_mean = 0
    integer(c_int) :: rff_features = 0
    integer(c_int) :: hyperparameter_mode = 0  ! GPR_HOPT_SCG
    integer(c_int) :: hyperparameter_objective = 0  ! GPR_HOBJ_NLML
    integer(c_int) :: max_inner_iter_gp = 0
    real(c_double) :: inner_conv_tol = 1.0d-3
    integer(c_int) :: trust_metric = 2  ! GPR_DIST_EMD
    integer(c_int) :: use_adaptive_trust = 0
    real(c_double) :: trust_radius = 0.5d0
    real(c_double) :: trust_adaptive_A = 1.3d0
    real(c_double) :: trust_adaptive_floor = 0.25d0
    real(c_double) :: trust_t_min = 0.15d0
    real(c_double) :: trust_delta_explore = 0.35d0
    integer(c_int) :: trust_half_life = 50
    real(c_double) :: trust_ratio_at_limit = 0.4d0
    integer(c_int) :: scalapack_block_size = 0
    integer(c_int) :: scalapack_nprow = 0
    real(c_double) :: lbfgs_max_move = 0.1d0
    integer(c_int) :: lbfgs_memory = 20
    real(c_double) :: lbfgs_inverse_curvature = 0.01d0
    real(c_double) :: lbfgs_finite_difference = 1.0d-6
    integer(c_int) :: lbfgs_auto_scale = 1
    integer(c_int) :: lbfgs_angle_reset = 1
    integer(c_int) :: lbfgs_distance_reset = 1
    integer(c_int) :: reparam_period = 0
    real(c_double) :: reparam_tol = -1.0d0
    integer(c_int) :: use_ff_prior_mean = 0
  end type

  !> Minimizer configuration (gpr_minimize_config_t). The initializers
  !> are gpr_minimize_config_defaults(), which MinimizeConfig() returns.
  !> max_iter bounds outer surrogate-relaxation cycles (up to 200 inner
  !> surrogate steps by default; override via
  !> gpr_minimize_request_max_inner_steps).
  type, public, bind(C) :: MinimizeConfig
    real(c_double) :: trust_radius = 0.1d0
    real(c_double) :: conv_tol = 5.0d-3
    integer(c_int) :: max_iter = 500
    integer(c_int) :: max_oracle_calls = 0
    integer(c_int) :: gp_train_iter = 300
    integer(c_int) :: n_initial_perturb = 4
    real(c_double) :: perturb_scale = 0.1d0
    real(c_double) :: max_move = 0.1d0
    integer(c_int) :: max_training_points = 0
    integer(c_int) :: fps_history = 0
    real(c_double) :: jitter_sigma2 = 1.0d-6
    integer(c_int) :: verbose = 1
    integer(c_int) :: seed = 42
  end type

  !> Dimer search configuration. Field order matches gpr_dimer_config_t;
  !> the initializers are gpr_dimer_config_defaults().
  type, public, bind(C) :: DimerConfig
    real(c_double) :: dimer_sep = 0.01d0
    real(c_double) :: T_dimer = 0.1d0
    integer(c_int) :: conv_norm = 0  ! GPR_NORM_L2
    real(c_double) :: T_anglerot_init = 0.0873d0  ! radians
    integer(c_int) :: num_iter_initrot = 6
    real(c_double) :: T_anglerot_gp = 0.01d0
    integer(c_int) :: num_iter_rot_gp = 0
    integer(c_int) :: initrot_nogp = 0
    real(c_double) :: step_length = 0.1d0
    real(c_double) :: max_step_length = 0.05d0
    real(c_double) :: disp_max = 0.5d0
    real(c_double) :: ratio_at_limit = 2.0d0 / 3.0d0
    integer(c_int) :: num_bigiter = 300
    integer(c_int) :: num_iter = 200
    integer(c_int) :: num_bigiter_initloc = 0
    integer(c_int) :: num_bigiter_initparam = 0
    integer(c_int) :: islarge_num_iter = 2
    integer(c_int) :: eval_image1 = 0
    integer(c_int) :: divisor_T_dimer_gp = 10
    integer(c_int) :: use_prune = 0
    integer(c_int) :: start_prune_at = 10
    integer(c_int) :: nprune_vals = 4
    real(c_double) :: prune_threshold = 0.5d0
    real(c_double) :: cell(9) = 0.0d0
    real(c_double) :: gp_sigma2 = 1.0d-4
    real(c_double) :: gp_jitter = 1.0d-4
    integer(c_int) :: gp_max_iter = 400
    integer(c_int) :: uncertainty_mode = 0  ! GPR_UQ_MAP
    real(c_double) :: variance_accept_tau = 0.0d0
    real(c_double) :: variance_accept_tau_relative = 0.0d0
    integer(c_int) :: use_psis_laplace = 0
    integer(c_int) :: use_psis_deterministic = 1
    integer(c_int) :: use_delta_method = 0
    integer(c_int) :: use_zbl_prior_mean = 0
    integer(c_int) :: report_level = 2
    integer(c_int) :: es_use_adaptive_threshold = 0
    real(c_double) :: es_threshold = 1.2d0
    real(c_double) :: es_adaptive_A = 1.3d0
    real(c_double) :: es_adaptive_floor = 0.25d0
    real(c_double) :: es_t_min = 0.15d0
    real(c_double) :: es_delta_explore = 0.35d0
    integer(c_int) :: es_half_life = 50
    integer(c_int) :: use_ff_prior_mean = 0
    integer(c_int) :: vibrational_stencil = 0
  end type

  !> Outcome of a dimer search (gpr_dimer_report_t). Two fields are
  !> inputs: max_oracle_calls, a budget of oracle calls that is never
  !> exceeded, with 0 for none, and certificate_step, the Cartesian
  !> displacement of the stencil that certifies the stopped midpoint, with
  !> 0 for the library step.
  type, public, bind(C) :: DimerReport
    integer(c_size_t) :: struct_size = 0
    integer(c_int) :: converged = 0
    integer(c_int) :: stop = GPR_DIMER_STOP_UNSPECIFIED
    real(c_double) :: curvature = 0.0d0
    real(c_double) :: final_force_norm = 0.0d0
    integer(c_long) :: n_force_calls = 0
    integer(c_long) :: n_gp_calls = 0
    integer(c_long) :: n_iterations = 0
    integer(c_int) :: max_oracle_calls = 0
    !> E_saddle + energy_zero_level is the absolute saddle energy.
    real(c_double) :: energy_zero_level = 0.0d0
    !> Input: displacement of the certificate stencil; 0 selects the
    !> library step.
    real(c_double) :: certificate_step = 0.0d0
    !> Oracle evaluations the certificate spent; not part of
    !> n_force_calls.
    integer(c_long) :: n_certificate_calls = 0
    !> 1 when the certificate found one negative mode.
    integer(c_int) :: certified = 0
  end type

  !> How a search bounds its training set (gpr_training_config_t, ABI
  !> 1.28). retain_rows, when associated, is c_funloc of a procedure with
  !> the gpr_retain_rows_interface; it runs first, then FPS-EMD to
  !> max_observations configurations (0 keeps every configuration).
  type, public, bind(C) :: TrainingConfig
    integer(c_size_t) :: struct_size = 0
    integer(c_int) :: max_observations = 0
    type(c_funptr) :: retain_rows = c_null_funptr
    type(c_ptr) :: retain_user_data = c_null_ptr
  end type

  !> Outcome of a NEB run (gpr_neb_report_t), from NEBResult%report.
  type, public, bind(C) :: NEBReport
    integer(c_size_t) :: struct_size = 0
    integer(c_int) :: converged = 0
    integer(c_int) :: convergence_status = GPR_NEB_NOT_CONVERGED
    !> 1 when a GP surrogate relaxed the band.
    integer(c_int) :: gp_used = 0
    integer(c_int) :: max_energy_image = 0
    integer(c_long) :: oracle_calls = 0
    integer(c_long) :: oracle_calls_to_convergence = 0
    !> Every oracle evaluation, band and dimer bursts together.
    integer(c_long) :: callback_calls = 0
    integer(c_long) :: outer_iterations = 0
    integer(c_long) :: hyperparameter_refits = 0
    real(c_double) :: barrier = 0.0d0
    real(c_double) :: reverse_barrier = 0.0d0
    integer(c_int) :: dimer_ran = 0
    integer(c_int) :: dimer_converged = 0
    integer(c_long) :: dimer_oracle_calls = 0
    integer(c_long) :: mmf_bursts = 0
    !> 1 when the band index certificate holds.
    integer(c_int) :: certified = 0
    !> Negative-mode count of that certificate.
    integer(c_int) :: index = 0
    !> Oracle evaluations the certificate spent. Not part of the
    !> search count (oracle_calls_to_convergence).
    integer(c_long) :: n_certificate_calls = 0
    !> Rows loaded from a seed (ABI 1.25). Not part of oracle_calls.
    integer(c_int) :: prior_observations = 0
  end type

  !> Options of the derivative primitives (gpr_derivative_options_t,
  !> ABI 1.20). The wrappers set struct_size.
  type, public, bind(C) :: DerivativeOptions
    integer(c_size_t) :: struct_size = 0
    integer(c_int) :: energy_unit = GPR_ENERGY_UNIT_NATIVE
    integer(c_int) :: length_unit = GPR_LENGTH_UNIT_NATIVE
    !> 1: project rigid translations and rotations.
    integer(c_int) :: project_rigid = 0
    !> Fail-closed posterior energy std; <= 0 disables the check.
    real(c_double) :: max_energy_std = 0.0d0
    !> Stencil step of the Hessian covariance; <= 0 means 1e-3.
    real(c_double) :: variance_step = 0.0d0
  end type

  !> Report of one derivative call (gpr_derivative_report_t, ABI 1.20).
  !> Written on success and on GPR_ERR_OUT_OF_SUPPORT.
  type, public, bind(C) :: DerivativeReport
    integer(c_size_t) :: struct_size = 0
    integer(c_int) :: energy_unit = 0
    integer(c_int) :: length_unit = 0
    integer(c_int) :: n_points = 0
    integer(c_int) :: projected = 0
    real(c_double) :: max_energy_std = 0.0d0
    !> 0-based point index of max_energy_std.
    integer(c_int) :: max_energy_std_point = -1
    real(c_double) :: max_translation_residual = -1.0d0
    real(c_double) :: max_rotation_residual = -1.0d0
    !> condition_fixed: 1 bordered factor, 0 refactored, else -1.
    integer(c_int) :: factor_appended = -1
  end type

  !> Prefactor options (gpr_htst_options_t, ABI 1.20); start from
  !> gpr_htst_options_defaults().
  type, public, bind(C) :: HTSTOptions
    integer(c_size_t) :: struct_size = 0
    integer(c_int) :: enabled = 1
    integer(c_int) :: mode = GPR_HTST_REFINED
    integer(c_int) :: project_translation = 1
    integer(c_int) :: project_rotation = 1
    integer(c_int) :: max_measured = 0
    real(c_double) :: omega_scale = 1.0d0
    real(c_double) :: tolerance = 1.0d-3
    real(c_double) :: fd_step = 1.0d-3
    real(c_double) :: variance_step = 0.0d0
  end type

  !> One half of the prefactor (gpr_htst_half_t, ABI 1.20).
  type, public, bind(C) :: HTSTHalf
    integer(c_size_t) :: struct_size = 0
    integer(c_int) :: status = GPR_HTST_UNAVAILABLE
    integer(c_int) :: kind = GPR_HTST_MINIMUM
    integer(c_int) :: source = GPR_HTST_SOURCE_REFINED
    integer(c_int) :: n_coords = 0
    integer(c_int) :: n_projected = 0
    integer(c_int) :: n_modes = 0
    integer(c_int) :: n_negative = 0
    integer(c_int) :: oracle_calls = 0
    integer(c_int) :: n_measured = 0
    integer(c_int) :: converged = 0
    real(c_double) :: ln_sum = 0.0d0
    !> GP-variance estimate of the spread of ln_sum, never a certificate.
    real(c_double) :: ln_sum_std = 0.0d0
    real(c_double) :: imaginary_frequency = 0.0d0
    !> omega_scale of ln_sum and the frequencies.
    real(c_double) :: omega_scale = 0.0d0
  end type

  !> Local-band knobs (gpr_local_band_config_t). The initializers are
  !> gpr_local_band_config_defaults(), which LocalBandConfig() returns.
  type, public, bind(C) :: LocalBandConfig
    real(c_double) :: fraction = 0.1d0
    real(c_double) :: radius = 0.0d0
    integer(c_int) :: window = 16
    real(c_double) :: trust = 0.3d0
    integer(c_int) :: inner_max = 20
    integer(c_int) :: refit_iters = 0
    real(c_double) :: inner_tol_factor = 0.5d0
    integer(c_int) :: phase = 1
    integer(c_int) :: refit_every = 4
    real(c_double) :: noise = 1.0d-3
    real(c_double) :: pair_cutoff = 9.5d0
    real(c_double) :: pair_spacing = 0.0d0
    real(c_double) :: far_trust = 0.5d0
    real(c_double) :: far_refresh = 0.05d0
    integer(c_int) :: initial_sweep = 1
    integer(c_int) :: batch = 1
    integer(c_int) :: batch_growth = 8
    integer(c_int) :: batch_max = 3
    integer(c_int) :: sweep_images = 0
    integer(c_int) :: jacobi = 0
    real(c_double) :: grow_radius = 3.0d0
    integer(c_int) :: safeguard = 1
    integer(c_int) :: keep_memory = 1
    integer(c_int) :: residual = 1
    real(c_double) :: pair_split = 7.0d0
    real(c_double) :: pair_tail_refresh = 0.0d0
    integer(c_int) :: cycles = 2
    integer(c_int) :: sweep = 0
    integer(c_int) :: force_stop_certificate = 0
    real(c_double) :: certificate_step = 0.0d0
    integer(c_int) :: vibrational_stencil = 0
  end type

  !> Initial path of a periodic band (gpr_periodic_band_initial_t).
  integer(c_int), parameter, public :: GPR_PERIODIC_BAND_LINEAR = 0
  integer(c_int), parameter, public :: GPR_PERIODIC_BAND_IDPP = 1
  integer(c_int), parameter, public :: GPR_PERIODIC_BAND_SIDPP = 2
  !> convergence_norm value that keeps the mode's own norm.
  integer(c_int), parameter, public :: GPR_PERIODIC_NORM_UNSET = -1

  !> Periodic local band (gpr_periodic_band_config_t). The initializers
  !> are gpr_periodic_band_config_defaults(), which PeriodicBandConfig()
  !> returns. The local knobs stay on LocalBandConfig.
  type, public, bind(C) :: PeriodicBandConfig
    real(c_double) :: fmax = 0.05d0
    real(c_double) :: spring_constant = 5.0d0
    real(c_double) :: max_move = 0.2d0
    integer(c_int) :: steps = 1000
    integer(c_int) :: climb = 1
    integer(c_int) :: initial = GPR_PERIODIC_BAND_LINEAR
    integer(c_int) :: seed = 42
    integer(c_int) :: verbose = 0
    integer(c_int) :: convergence_norm = GPR_PERIODIC_NORM_UNSET
  end type

  !> OCINEB dimer-burst controls (gpr_ocineb_config_t). The initializers
  !> are gpr_ocineb_config_defaults(), which OCINEBConfig() returns.
  type, public, bind(C) :: OCINEBConfig
    integer(c_int) :: use_mmf = 1
    real(c_double) :: trigger_force = 0.0d0
    real(c_double) :: trigger_factor = 0.31d0
    integer(c_long) :: max_steps = 0
    real(c_double) :: alignment_cos_tol = 0.85d0
    real(c_double) :: force_tolerance = 0.05d0
    integer(c_int) :: dimer_max_phases = 0
    integer(c_int) :: dimer_max_inner_iter = 0
    integer(c_int) :: dimer_max_rot_iter = 10
    integer(c_int) :: dimer_eval_image1 = 1
    real(c_double) :: perturb_along_tangent = 0.05d0
    real(c_double) :: max_burst_displacement = 0.0d0
  end type

  !> The C atoms descriptor (gpr_atoms_config_t). AtomsConfig(n, ...) fills
  !> it; it is public so its layout can be checked against the header.
  type, public, bind(C) :: AtomsDescriptor
    integer(c_int) :: n_atoms_total = 0
    type(c_ptr) :: is_frozen = c_null_ptr
    type(c_ptr) :: atom_types = c_null_ptr
    type(c_ptr) :: atomic_nrs = c_null_ptr
    type(c_ptr) :: positions = c_null_ptr
    real(c_double) :: actdist_fro = 0.0d0
  end type

  !> Report of held-out random-feature selection (gpr_rff_selection_t).
  type, public, bind(C) :: RFFSelection
    integer(c_int) :: accepted = 0
    integer(c_int) :: deferred = 0
    integer(c_int) :: automatic = 0
    integer(c_int) :: features = 0
    integer(c_int) :: start_features = 0
    integer(c_int) :: limit_features = 0
    integer(c_int) :: fit_geometries = 0
    integer(c_int) :: holdout_geometries = 0
    integer(c_int) :: full_geometries = 0
    integer(c_int) :: cartesian_dimension = 0
    integer(c_int) :: joint_rows = 0
    real(c_double) :: force_tol_fraction = 0.0d0
    real(c_double) :: force_convergence_tolerance = 0.0d0
    real(c_double) :: energy_tolerance = 0.0d0
    real(c_double) :: force_tolerance = 0.0d0
    real(c_double) :: energy_noise = 0.0d0
    real(c_double) :: gradient_noise = 0.0d0
    real(c_double) :: max_energy_error = 0.0d0
    real(c_double) :: max_force_error = 0.0d0
    real(c_double) :: max_energy_oracle_error = 0.0d0
    real(c_double) :: max_force_oracle_error = 0.0d0
    real(c_double) :: exact_energy_oracle_error = 0.0d0
    real(c_double) :: exact_force_oracle_error = 0.0d0
    integer(c_long_long) :: exact_gram_bytes = 0
    integer(c_long_long) :: memory_cap_bytes = 0
    integer(c_long_long) :: full_gram_bytes = 0
  end type

  !> Condition-floored noise and certificate gap of a trained model
  !> (gpr_noise_floor_report_t, ABI 1.14).
  type, public, bind(C) :: NoiseFloorReport
    real(c_double) :: sigma2_requested = 0.0d0
    real(c_double) :: sigma2_floored = 0.0d0
    real(c_double) :: certificate_gap = 0.0d0
    real(c_double) :: sigma2_interval = 0.0d0
    integer(c_int) :: floor_active = 0
    integer(c_int) :: certified = 0
  end type

  !> Lennard-Jones oracle adapter parameters (gpr_lj_params_t).
  type, public, bind(C) :: LJParams
    integer(c_int) :: n_atoms = 0
    real(c_double) :: epsilon = 1.0d0
    real(c_double) :: sigma = 1.0d0
  end type

  ! The configuration types also construct from the loaded library.
  interface AtomsDescriptor
    module procedure gpr_atoms_config_defaults
  end interface
  interface ModelConfig
    module procedure gpr_model_config_defaults
  end interface
  interface NEBConfig
    module procedure gpr_neb_config_defaults
  end interface
  interface MinimizeConfig
    module procedure gpr_minimize_config_defaults
  end interface
  interface OCINEBConfig
    module procedure gpr_ocineb_config_defaults
  end interface
  interface LocalBandConfig
    module procedure gpr_local_band_config_defaults
  end interface
  interface PeriodicBandConfig
    module procedure gpr_periodic_band_config_defaults
  end interface

  ! =====================================================================
  ! Callback interfaces (public: user procedures implement them)
  ! =====================================================================

  abstract interface
    !> gpr_oracle_fn: energy and gradient at positions. A failed
    !> evaluation sets a non-finite energy.
    subroutine gpr_oracle_interface(n_coords, positions, energy, gradient, &
        user_data) bind(C)
      import :: c_int, c_double, c_ptr
      integer(c_int), value :: n_coords
      real(c_double), intent(in) :: positions(n_coords)
      real(c_double), intent(out) :: energy
      real(c_double), intent(out) :: gradient(n_coords)
      type(c_ptr), value :: user_data
    end subroutine

    !> gpr_force_fn: energy and forces of n_atoms atoms. energy_noise_rms
    !> (a standard deviation in eV) and box may be C_NULL_PTR. A failed
    !> evaluation sets a non-finite energy.
    subroutine gpr_force_interface(n_atoms, positions, atomic_nrs, forces, &
        energy, energy_noise_rms, box, user_data) bind(C)
      import :: c_long, c_int, c_double, c_ptr
      integer(c_long), value :: n_atoms
      real(c_double), intent(in) :: positions(3 * n_atoms)
      integer(c_int), intent(in) :: atomic_nrs(n_atoms)
      real(c_double), intent(out) :: forces(3 * n_atoms)
      real(c_double), intent(out) :: energy
      type(c_ptr), value :: energy_noise_rms, box, user_data
    end subroutine

    !> gpr_force_with_uncertainty_fn: energy, forces, energy_noise_rms and
    !> force_noise_rms of n_atoms atoms. Noise and box pointers may be
    !> C_NULL_PTR. A failed evaluation sets a non-finite energy.
    subroutine gpr_force_with_uncertainty_interface(n_atoms, positions, &
        atomic_nrs, forces, energy, energy_noise_rms, force_noise_rms, box, &
        user_data) bind(C)
      import :: c_long, c_int, c_double, c_ptr
      integer(c_long), value :: n_atoms
      real(c_double), intent(in) :: positions(3 * n_atoms)
      integer(c_int), intent(in) :: atomic_nrs(n_atoms)
      real(c_double), intent(out) :: forces(3 * n_atoms)
      real(c_double), intent(out) :: energy
      type(c_ptr), value :: energy_noise_rms, force_noise_rms, box, user_data
    end subroutine

    !> gpr_hvp_fn: Hessian-vector-product callback at a fixed point (ABI 1.20).
    !> Writes H(positions) * vector into hv_out; non-finite entries signal failure.
    subroutine gpr_hvp_interface(n_coords, positions, vector, hv_out, &
        user_data) bind(C)
      import :: c_int, c_double, c_ptr
      integer(c_int), value :: n_coords
      real(c_double), intent(in) :: positions(n_coords), vector(n_coords)
      real(c_double), intent(out) :: hv_out(n_coords)
      type(c_ptr), value :: user_data
    end subroutine

    !> gpr_retain_rows_fn: indices (0-based) of the training rows to keep.
    !> positions is n_rows by n_coords, row-major (in Fortran, positions(k, i)
    !> is coordinate k of row i). Return 0 to apply keep(1:n_keep).
    function gpr_retain_rows_interface(n_rows, n_coords, positions, keep, &
        n_keep, user_data) result(status) bind(C)
      import :: c_int, c_double, c_ptr
      integer(c_int), value :: n_rows, n_coords
      real(c_double), intent(in) :: positions(n_coords, n_rows)
      integer(c_int), intent(out) :: keep(n_rows)
      integer(c_int), intent(out) :: n_keep
      type(c_ptr), value :: user_data
      integer(c_int) :: status
    end function
  end interface

  public :: gpr_oracle_interface, gpr_force_interface
  public :: gpr_force_with_uncertainty_interface, gpr_hvp_interface
  public :: gpr_retain_rows_interface

  ! =====================================================================
  ! C API bindings added in ABI 1.1 (private)
  ! =====================================================================

  interface
    integer(c_size_t) function c_strlen(s) bind(C, name='strlen')
      import :: c_ptr, c_size_t
      type(c_ptr), value :: s
    end function

    subroutine c_gpr_abi_version(major, minor) bind(C, name='gpr_abi_version')
      import :: c_int
      integer(c_int), intent(out) :: major, minor
    end subroutine

    integer(c_int) function c_gpr_abi_check(major, minor) &
        bind(C, name='gpr_abi_check')
      import :: c_int
      integer(c_int), value :: major, minor
    end function

    integer(c_size_t) function c_gpr_last_error_copy(buf, capacity) &
        bind(C, name='gpr_last_error_copy')
      import :: c_char, c_size_t
      character(kind=c_char), intent(out) :: buf(*)
      integer(c_size_t), value :: capacity
    end function

    integer(c_int) function c_gpr_last_status() bind(C, name='gpr_last_status')
      import :: c_int
    end function

    integer(c_int) function c_gpr_set_linalg_threads(n) &
        bind(C, name='gpr_set_linalg_threads')
      import :: c_int
      integer(c_int), value :: n
    end function

    integer(c_int) function c_gpr_set_training_product(spec) &
        bind(C, name='gpr_set_training_product')
      import :: c_int, c_char
      character(kind=c_char), intent(in) :: spec(*)
    end function

    integer(c_int) function c_gpr_training_product_configured() &
        bind(C, name='gpr_training_product_configured')
      import :: c_int
    end function

    integer(c_int) function c_gpr_check_model_package(path) &
        bind(C, name='gpr_check_model_package')
      import :: c_int, c_char
      character(kind=c_char), intent(in) :: path(*)
    end function

    type(DimerConfig) function c_gpr_dimer_config_defaults() &
        bind(C, name='gpr_dimer_config_defaults')
      import :: DimerConfig
    end function

    type(c_ptr) function c_gpr_potential_from_force(fn, user_data) &
        bind(C, name='gpr_potential_from_force')
      import :: c_ptr, c_funptr
      type(c_funptr), value :: fn
      type(c_ptr), value :: user_data
    end function

    subroutine c_gpr_potential_destroy(pot) &
        bind(C, name='gpr_potential_destroy')
      import :: c_ptr
      type(c_ptr), value :: pot
    end subroutine

    ! No INTENT on the outputs: an early error leaves them unchanged.
    integer(c_int) function c_gpr_dimer_search_report(pot, atoms, R_init, &
        orient_init, config, R_obs, E_obs, G_obs, n_init_obs, R_saddle, &
        E_saddle, orient_out, report) bind(C, name='gpr_dimer_search_report')
      import :: c_ptr, c_int, c_double, DimerConfig, DimerReport
      type(c_ptr), value :: pot, atoms
      real(c_double), intent(in) :: R_init(*), orient_init(*)
      type(DimerConfig), intent(in) :: config
      type(c_ptr), value :: R_obs, E_obs, G_obs
      integer(c_int), value :: n_init_obs
      real(c_double) :: R_saddle(*), E_saddle
      type(c_ptr), value :: orient_out
      type(DimerReport) :: report
    end function

    type(TrainingConfig) function c_gpr_training_config_defaults() &
        bind(C, name='gpr_training_config_defaults')
      import :: TrainingConfig
    end function

    integer(c_int) function c_gpr_dimer_search_training(pot, atoms, R_init, &
        orient_init, config, training, R_obs, E_obs, G_obs, n_init_obs, &
        R_saddle, E_saddle, orient_out, report) &
        bind(C, name='gpr_dimer_search_training')
      import :: c_ptr, c_int, c_double, DimerConfig, DimerReport, &
          TrainingConfig
      type(c_ptr), value :: pot, atoms
      real(c_double), intent(in) :: R_init(*), orient_init(*)
      type(DimerConfig), intent(in) :: config
      type(TrainingConfig), intent(in) :: training
      type(c_ptr), value :: R_obs, E_obs, G_obs
      integer(c_int), value :: n_init_obs
      real(c_double) :: R_saddle(*), E_saddle
      type(c_ptr), value :: orient_out
      type(DimerReport) :: report
    end function

    type(c_ptr) function c_gpr_neb_search(oracle, user_data, R_i, R_f, &
        n_coords, n_images, config) bind(C, name='gpr_neb_search')
      import :: c_ptr, c_int, c_double, c_funptr, NEBConfig
      type(c_funptr), value :: oracle
      type(c_ptr), value :: user_data
      real(c_double), intent(in) :: R_i(*), R_f(*)
      integer(c_int), value :: n_coords, n_images
      type(NEBConfig), intent(in) :: config
    end function

    type(LocalBandConfig) function c_gpr_local_band_config_defaults() &
        bind(C, name='gpr_local_band_config_defaults')
      import :: LocalBandConfig
    end function

    integer(c_int) function c_gpr_neb_request_index_certificate(enable, step) &
        bind(C, name='gpr_neb_request_index_certificate')
      import :: c_int, c_double
      integer(c_int), value :: enable
      real(c_double), value :: step
    end function

    integer(c_int) function c_gpr_neb_request_sidpp(enable) &
        bind(C, name='gpr_neb_request_sidpp')
      import :: c_int
      integer(c_int), value :: enable
    end function

    integer(c_int) function c_gpr_neb_request_vibrational_stencil(mode) &
        bind(C, name='gpr_neb_request_vibrational_stencil')
      import :: c_int
      integer(c_int), value :: mode
    end function

    type(c_ptr) function c_gpr_neb_search_local(oracle, user_data, atoms, &
        box, R_i, R_f, n_coords, n_images, config, local) &
        bind(C, name='gpr_neb_search_local')
      import :: c_ptr, c_int, c_double, c_funptr, NEBConfig, LocalBandConfig
      type(c_funptr), value :: oracle
      type(c_ptr), value :: user_data, atoms, box
      real(c_double), intent(in) :: R_i(*), R_f(*)
      integer(c_int), value :: n_coords, n_images
      type(c_ptr), value :: config, local
    end function

    type(c_ptr) function c_gpr_neb_search_local_potential(pot, atomic_nrs, &
        box, atoms, R_i, R_f, n_coords, n_images, config, local) &
        bind(C, name='gpr_neb_search_local_potential')
      import :: c_ptr, c_int, c_double, NEBConfig, LocalBandConfig
      type(c_ptr), value :: pot, atomic_nrs, box, atoms
      real(c_double), intent(in) :: R_i(*), R_f(*)
      integer(c_int), value :: n_coords, n_images
      type(c_ptr), value :: config, local
    end function

    type(PeriodicBandConfig) function c_gpr_periodic_band_config_defaults() &
        bind(C, name='gpr_periodic_band_config_defaults')
      import :: PeriodicBandConfig
    end function

    type(c_ptr) function c_gpr_neb_search_periodic(oracle, user_data, atoms, &
        box, R_i, R_f, n_coords, n_images, periodic, local) &
        bind(C, name='gpr_neb_search_periodic')
      import :: c_ptr, c_int, c_double, c_funptr, PeriodicBandConfig, &
          LocalBandConfig
      type(c_funptr), value :: oracle
      type(c_ptr), value :: user_data, atoms, box
      real(c_double), intent(in) :: R_i(*), R_f(*)
      integer(c_int), value :: n_coords, n_images
      type(c_ptr), value :: periodic, local
    end function

    type(c_ptr) function c_gpr_neb_search_periodic_potential(pot, atomic_nrs, &
        box, atoms, R_i, R_f, n_coords, n_images, periodic, local) &
        bind(C, name='gpr_neb_search_periodic_potential')
      import :: c_ptr, c_int, c_double, PeriodicBandConfig, LocalBandConfig
      type(c_ptr), value :: pot, atomic_nrs, box, atoms
      real(c_double), intent(in) :: R_i(*), R_f(*)
      integer(c_int), value :: n_coords, n_images
      type(c_ptr), value :: periodic, local
    end function

    integer(c_int) function c_gpr_neb_result_convergence_status(r) &
        bind(C, name='gpr_neb_result_convergence_status')
      import :: c_ptr, c_int
      type(c_ptr), value :: r
    end function

    integer(c_int) function c_gpr_neb_result_outer_iterations(r) &
        bind(C, name='gpr_neb_result_outer_iterations')
      import :: c_ptr, c_int
      type(c_ptr), value :: r
    end function

    integer(c_int) function c_gpr_neb_result_all_energies(r, out, n) &
        bind(C, name='gpr_neb_result_all_energies')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: r
      real(c_double), intent(out) :: out(*)
      integer(c_int), value :: n
    end function

    integer(c_int) function c_gpr_minimize_request_max_inner_steps( &
        max_inner_steps) &
        bind(C, name='gpr_minimize_request_max_inner_steps')
      import :: c_int
      integer(c_int), value :: max_inner_steps
    end function

    integer(c_int) function c_gpr_minimize(oracle, user_data, R_init, &
        n_coords, atoms, config, R_final, E_final, G_final, conv, n_calls) &
        bind(C, name='gpr_minimize')
      import :: c_ptr, c_int, c_double, c_funptr, MinimizeConfig
      type(c_funptr), value :: oracle
      type(c_ptr), value :: user_data, atoms
      real(c_double), intent(in) :: R_init(*)
      integer(c_int), value :: n_coords
      type(MinimizeConfig), intent(in) :: config
      real(c_double) :: R_final(*), E_final, G_final(*)
      integer(c_int) :: conv, n_calls
    end function
  end interface

  ! =====================================================================
  ! C API bindings: configuration defaults, atoms descriptors, the rest
  ! of the model and NEB surface, introspection, and ABI 1.2 (private)
  ! =====================================================================

  interface
    type(ModelConfig) function c_gpr_model_config_defaults() &
        bind(C, name='gpr_model_config_defaults')
      import :: ModelConfig
    end function

    type(NEBConfig) function c_gpr_neb_config_defaults() &
        bind(C, name='gpr_neb_config_defaults')
      import :: NEBConfig
    end function

    type(MinimizeConfig) function c_gpr_minimize_config_defaults() &
        bind(C, name='gpr_minimize_config_defaults')
      import :: MinimizeConfig
    end function

    type(OCINEBConfig) function c_gpr_ocineb_config_defaults() &
        bind(C, name='gpr_ocineb_config_defaults')
      import :: OCINEBConfig
    end function

    type(c_ptr) function c_gpr_atoms_create(config) &
        bind(C, name='gpr_atoms_create')
      import :: c_ptr, AtomsDescriptor
      type(AtomsDescriptor), intent(in) :: config
    end function

    integer(c_int) function c_gpr_model_type(model) &
        bind(C, name='gpr_model_type')
      import :: c_ptr, c_int
      type(c_ptr), value :: model
    end function

    integer(c_int) function c_gpr_model_predict_full_checked(model, R_q, &
        R_len, E, G, G_len, vE, vG, vG_len, n_coords) &
        bind(C, name='gpr_model_predict_full_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      integer(c_size_t), value :: R_len
      real(c_double) :: E, G(*), vE, vG(*)
      integer(c_size_t), value :: G_len, vG_len
      integer(c_int), value :: n_coords
    end function

    integer(c_int) function c_gpr_model_predict_batch_checked(model, R_q, &
        R_len, E, E_len, G, G_len, vE, vE_len, vG, vG_len, n_queries, &
        n_coords) bind(C, name='gpr_model_predict_batch_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      integer(c_size_t), value :: R_len
      real(c_double) :: E(*), G(*)
      integer(c_size_t), value :: E_len, G_len
      type(c_ptr), value :: vE, vG
      integer(c_size_t), value :: vE_len, vG_len
      integer(c_int), value :: n_queries, n_coords
    end function

    integer(c_int) function c_gpr_model_predict_hessian_checked( &
        model, R_q, R_len, H, H_len, n_coords) &
        bind(C, name='gpr_model_predict_hessian_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      integer(c_size_t), value :: R_len
      real(c_double) :: H(*)
      integer(c_size_t), value :: H_len
      integer(c_int), value :: n_coords
    end function

    integer(c_int) function c_gpr_model_predict_hessian_action_checked( &
        model, R_q, R_len, v, v_len, Hv, Hv_len, n_coords) &
        bind(C, name='gpr_model_predict_hessian_action_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*), v(*)
      integer(c_size_t), value :: R_len, v_len
      real(c_double) :: Hv(*)
      integer(c_size_t), value :: Hv_len
      integer(c_int), value :: n_coords
    end function

    integer(c_int) function c_gpr_model_prediction_supported_checked( &
        model, R_q, R_len, n_coords, supported) &
        bind(C, name='gpr_model_prediction_supported_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      integer(c_size_t), value :: R_len
      integer(c_int), value :: n_coords
      integer(c_int) :: supported
    end function

    integer(c_int) function c_gpr_model_predict_energy_variance_interval( &
        model, R_q, n_queries, n_coords, lower, upper) &
        bind(C, name='gpr_model_predict_energy_variance_interval')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      integer(c_int), value :: n_queries, n_coords
      real(c_double) :: lower(*), upper(*)
    end function

    integer(c_int) function &
        c_gpr_model_predict_energy_variance_interval_checked( &
        model, R_q, R_len, n_queries, n_coords, lower, lower_len, upper, &
        upper_len) &
        bind(C, name='gpr_model_predict_energy_variance_interval_checked')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      integer(c_size_t), value :: R_len
      integer(c_int), value :: n_queries, n_coords
      real(c_double) :: lower(*), upper(*)
      integer(c_size_t), value :: lower_len, upper_len
    end function

    integer(c_int) function c_gpr_neb_result_max_energy_image(r) &
        bind(C, name='gpr_neb_result_max_energy_image')
      import :: c_ptr, c_int
      type(c_ptr), value :: r
    end function

    integer(c_int) function c_gpr_neb_result_report(r, report) &
        bind(C, name='gpr_neb_result_report')
      import :: c_ptr, c_int, NEBReport
      type(c_ptr), value :: r
      type(NEBReport) :: report
    end function

    type(c_ptr) function c_gpr_neb_search_potential(pot, atomic_nrs, box, &
        R_i, R_f, n_coords, n_images, config) &
        bind(C, name='gpr_neb_search_potential')
      import :: c_ptr, c_int, c_double, NEBConfig
      type(c_ptr), value :: pot
      integer(c_int), intent(in) :: atomic_nrs(*)
      real(c_double), intent(in) :: box(9), R_i(*), R_f(*)
      integer(c_int), value :: n_coords, n_images
      type(NEBConfig), intent(in) :: config
    end function

    type(c_ptr) function c_gpr_neb_search_gp(oracle, user_data, atoms, &
        model, R_i, R_f, n_coords, n_images, config) &
        bind(C, name='gpr_neb_search_gp')
      import :: c_ptr, c_int, c_double, c_funptr, NEBConfig
      type(c_funptr), value :: oracle
      type(c_ptr), value :: user_data, atoms, model
      real(c_double), intent(in) :: R_i(*), R_f(*)
      integer(c_int), value :: n_coords, n_images
      type(NEBConfig), intent(in) :: config
    end function

    type(c_ptr) function c_gpr_neb_search_gp_potential(pot, atoms, box, &
        model, R_i, R_f, n_coords, n_images, config) &
        bind(C, name='gpr_neb_search_gp_potential')
      import :: c_ptr, c_int, c_double, NEBConfig
      type(c_ptr), value :: pot, atoms, box, model
      real(c_double), intent(in) :: R_i(*), R_f(*)
      integer(c_int), value :: n_coords, n_images
      type(NEBConfig), intent(in) :: config
    end function

    type(c_ptr) function c_gpr_ocineb_search(oracle, user_data, atoms, &
        model, R_i, R_f, n_coords, n_images, config, oci) &
        bind(C, name='gpr_ocineb_search')
      import :: c_ptr, c_int, c_double, c_funptr, NEBConfig
      type(c_funptr), value :: oracle
      type(c_ptr), value :: user_data, atoms, model
      real(c_double), intent(in) :: R_i(*), R_f(*)
      integer(c_int), value :: n_coords, n_images
      type(NEBConfig), intent(in) :: config
      type(c_ptr), value :: oci
    end function

    type(c_ptr) function c_gpr_status_name(status) &
        bind(C, name='gpr_status_name')
      import :: c_ptr, c_int
      integer(c_int), value :: status
    end function

    subroutine c_gpr_version_components(major, minor, patch) &
        bind(C, name='gpr_version_components')
      import :: c_int
      integer(c_int), intent(out) :: major, minor, patch
    end subroutine

    type(c_ptr) function c_gpr_backend_name() bind(C, name='gpr_backend_name')
      import :: c_ptr
    end function

    integer(c_int) function c_gpr_backend_requires_mpi() &
        bind(C, name='gpr_backend_requires_mpi')
      import :: c_int
    end function

    integer(c_int) function c_gpr_mpi_initialized() &
        bind(C, name='gpr_mpi_initialized')
      import :: c_int
    end function

    integer(c_int) function c_gpr_mpi_world_rank() &
        bind(C, name='gpr_mpi_world_rank')
      import :: c_int
    end function

    integer(c_int) function c_gpr_mpi_world_size() &
        bind(C, name='gpr_mpi_world_size')
      import :: c_int
    end function

    integer(c_int) function c_gpr_omp_max_threads() &
        bind(C, name='gpr_omp_max_threads')
      import :: c_int
    end function

    type(c_ptr) function c_gpr_last_error_raw() bind(C, name='gpr_last_error')
      import :: c_ptr
    end function

    type(AtomsDescriptor) function c_gpr_atoms_config_defaults() &
        bind(C, name='gpr_atoms_config_defaults')
      import :: AtomsDescriptor
    end function

    type(AtomsDescriptor) function c_gpr_atoms_simple(n_atoms) &
        bind(C, name='gpr_atoms_simple')
      import :: AtomsDescriptor, c_int
      integer(c_int), value :: n_atoms
    end function

    integer(c_int) function c_gpr_model_fit_iterations(model) &
        bind(C, name='gpr_model_fit_iterations')
      import :: c_ptr, c_int
      type(c_ptr), value :: model
    end function

    integer(c_int) function c_gpr_model_fit_restarts(model, out) &
        bind(C, name='gpr_model_fit_restarts')
      import :: c_ptr, c_int
      type(c_ptr), value :: model
      integer(c_int) :: out
    end function

    type(c_ptr) function c_gpr_model_fit_stop_reason(model) &
        bind(C, name='gpr_model_fit_stop_reason')
      import :: c_ptr
      type(c_ptr), value :: model
    end function

    integer(c_int) function c_gpr_model_fit_kept(model, failed, reason, &
        likelihood, lengthscales, capacity) &
        bind(C, name='gpr_model_fit_kept')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      integer(c_int) :: failed
      type(c_ptr) :: reason
      real(c_double) :: likelihood, lengthscales(*)
      integer(c_int), value :: capacity
    end function

    type(c_ptr) function c_gpr_build_report() bind(C, name='gpr_build_report')
      import :: c_ptr
    end function

    integer(c_int) function c_gpr_neb_request_rgmin_method(name) &
        bind(C, name='gpr_neb_request_rgmin_method')
      import :: c_int, c_ptr
      type(c_ptr), value :: name
    end function

    integer(c_int) function c_gpr_neb_request_restart(path) &
        bind(C, name='gpr_neb_request_restart')
      import :: c_int, c_ptr
      type(c_ptr), value :: path
    end function

    integer(c_int) function c_gpr_set_tile_threads(threads) &
        bind(C, name='gpr_set_tile_threads')
      import :: c_int
      integer(c_int), value :: threads
    end function

    integer(c_int) function c_gpr_tile_threads() &
        bind(C, name='gpr_tile_threads')
      import :: c_int
    end function

    type(c_ptr) function c_gpr_potential_from_name(name, parameters) &
        bind(C, name='gpr_potential_from_name')
      import :: c_ptr
      type(c_ptr), value :: name, parameters
    end function

    integer(c_int) function c_gpr_minimize_potential(pot, atomic_nrs, box, &
        R_init, n_coords, atoms, config, R_final, E_final, G_final, conv, &
        n_calls) bind(C, name='gpr_minimize_potential')
      import :: c_ptr, c_int, c_double, MinimizeConfig
      type(c_ptr), value :: pot, atoms
      integer(c_int), intent(in) :: atomic_nrs(*)
      real(c_double), intent(in) :: box(*), R_init(*)
      integer(c_int), value :: n_coords
      type(MinimizeConfig), intent(in) :: config
      real(c_double) :: R_final(*), E_final, G_final(*)
      integer(c_int) :: conv, n_calls
    end function

    subroutine c_gpr_train_phase_reset() bind(C, name='gpr_train_phase_reset')
    end subroutine

    subroutine c_gpr_train_phase_read(factor_s, solve_s, eigen_s, kernel_s, &
        hessian_s) bind(C, name='gpr_train_phase_read')
      import :: c_ptr
      type(c_ptr), value :: factor_s, solve_s, eigen_s, kernel_s, hessian_s
    end subroutine

    subroutine c_gpr_train_phase_read_leaves(setup_s, descriptor_s, &
        posterior_s, subset_s, objective_s, condition_s, cache_s, &
        curvature_s, energy_s, schedule_s) &
        bind(C, name='gpr_train_phase_read_leaves')
      import :: c_ptr
      type(c_ptr), value :: setup_s, descriptor_s, posterior_s, subset_s
      type(c_ptr), value :: objective_s, condition_s, cache_s, curvature_s
      type(c_ptr), value :: energy_s, schedule_s
    end subroutine

    integer(c_int) function c_gpr_model_predict_hessian(model, R_q, H_out, &
        n_coords) bind(C, name='gpr_model_predict_hessian')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      real(c_double) :: H_out(*)
      integer(c_int), value :: n_coords
    end function

    integer(c_int) function c_gpr_model_prediction_factors(model, R_q, &
        n_coords, energy, scale, mean, kstar, weights, capacity, order) &
        bind(C, name='gpr_model_prediction_factors')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      integer(c_int), value :: n_coords, capacity
      real(c_double) :: energy, scale, mean, kstar(*), weights(*)
      integer(c_int) :: order
    end function

    integer(c_int) function c_gpr_model_set_rff_features(model, n_features, &
        force_tol_fraction) bind(C, name='gpr_model_set_rff_features')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      integer(c_int), value :: n_features
      real(c_double), value :: force_tol_fraction
    end function

    integer(c_int) function c_gpr_model_get_noise_floor_report(model, out) &
        bind(C, name='gpr_model_get_noise_floor_report')
      import :: c_ptr, c_int, NoiseFloorReport
      type(c_ptr), value :: model
      type(NoiseFloorReport) :: out
    end function

    integer(c_int) function c_gpr_model_get_rff_selection(model, out) &
        bind(C, name='gpr_model_get_rff_selection')
      import :: c_ptr, c_int, RFFSelection
      type(c_ptr), value :: model
      type(RFFSelection) :: out
    end function

    integer(c_int) function c_gpr_model_set_rigid_null_deflation(model, &
        enabled) bind(C, name='gpr_model_set_rigid_null_deflation')
      import :: c_ptr, c_int
      type(c_ptr), value :: model
      integer(c_int), value :: enabled
    end function

    integer(c_int) function c_gpr_model_get_rigid_null_deflation(model, out) &
        bind(C, name='gpr_model_get_rigid_null_deflation')
      import :: c_ptr, c_int
      type(c_ptr), value :: model
      integer(c_int) :: out
    end function

    integer(c_int) function c_gpr_model_set_fit_rows(model, rows) &
        bind(C, name='gpr_model_set_fit_rows')
      import :: c_ptr, c_int
      type(c_ptr), value :: model
      integer(c_int), value :: rows
    end function

    integer(c_int) function c_gpr_model_get_fit_rows(model, out) &
        bind(C, name='gpr_model_get_fit_rows')
      import :: c_ptr, c_int
      type(c_ptr), value :: model
      integer(c_int) :: out
    end function

    integer(c_int) function c_gpr_set_prior_mean_potential(spec) &
        bind(C, name='gpr_set_prior_mean_potential')
      import :: c_int, c_char
      character(kind=c_char), intent(in) :: spec(*)
    end function

    integer(c_int) function c_gpr_model_set_prior_mean_potential(model, &
        spec) bind(C, name='gpr_model_set_prior_mean_potential')
      import :: c_ptr, c_int, c_char
      type(c_ptr), value :: model
      character(kind=c_char), intent(in) :: spec(*)
    end function

    type(c_ptr) function c_gpr_potential_from_force_with_uncertainty(fn, &
        user_data) bind(C, name='gpr_potential_from_force_with_uncertainty')
      import :: c_ptr, c_funptr
      type(c_funptr), value :: fn
      type(c_ptr), value :: user_data
    end function

    integer(c_int) function c_gpr_potential_force(pot, n_atoms, R, &
        atomic_nrs, F, energy, energy_noise_rms, box) &
        bind(C, name='gpr_potential_force')
      import :: c_ptr, c_long, c_int, c_double
      type(c_ptr), value :: pot, energy_noise_rms, box
      integer(c_long), value :: n_atoms
      real(c_double), intent(in) :: R(*)
      integer(c_int), intent(in) :: atomic_nrs(*)
      real(c_double) :: F(*), energy
    end function

    integer(c_int) function c_gpr_potential_force_with_uncertainty(pot, &
        n_atoms, R, atomic_nrs, F, energy, energy_noise_rms, &
        force_noise_rms, box) &
        bind(C, name='gpr_potential_force_with_uncertainty')
      import :: c_ptr, c_long, c_int, c_double
      type(c_ptr), value :: pot, energy_noise_rms, force_noise_rms, box
      integer(c_long), value :: n_atoms
      real(c_double), intent(in) :: R(*)
      integer(c_int), intent(in) :: atomic_nrs(*)
      real(c_double) :: F(*), energy
    end function

    integer(c_int) function c_gpr_dimer_search(force_fn, user_data, atoms, &
        R_init, orient_init, config, R_obs, E_obs, G_obs, n_init_obs, &
        R_saddle, E_saddle, orient_out, curvature, n_force_calls, &
        n_gp_calls) bind(C, name='gpr_dimer_search')
      import :: c_ptr, c_funptr, c_int, c_double, DimerConfig
      type(c_funptr), value :: force_fn
      type(c_ptr), value :: user_data, atoms, R_obs, E_obs, G_obs
      type(c_ptr), value :: orient_out, curvature, n_force_calls, n_gp_calls
      real(c_double), intent(in) :: R_init(*), orient_init(*)
      type(DimerConfig), intent(in) :: config
      integer(c_int), value :: n_init_obs
      real(c_double) :: R_saddle(*), E_saddle
    end function

    integer(c_int) function c_gpr_dimer_search_potential(pot, atoms, R_init, &
        orient_init, config, R_obs, E_obs, G_obs, n_init_obs, R_saddle, &
        E_saddle, orient_out, curvature, n_force_calls, n_gp_calls) &
        bind(C, name='gpr_dimer_search_potential')
      import :: c_ptr, c_int, c_double, DimerConfig
      type(c_ptr), value :: pot, atoms, R_obs, E_obs, G_obs
      type(c_ptr), value :: orient_out, curvature, n_force_calls, n_gp_calls
      real(c_double), intent(in) :: R_init(*), orient_init(*)
      type(DimerConfig), intent(in) :: config
      integer(c_int), value :: n_init_obs
      real(c_double) :: R_saddle(*), E_saddle
    end function

    subroutine c_gpr_oracle_lj(nc, pos, E, G, ud) bind(C, name='gpr_oracle_lj')
      import :: c_int, c_double, c_ptr
      integer(c_int), value :: nc
      real(c_double), intent(in) :: pos(*)
      real(c_double), intent(out) :: E, G(*)
      type(c_ptr), value :: ud
    end subroutine

    ! Unchecked C model entries declared for complete ABI coverage; GPModel
    ! delegates to the *_checked variants above.
    integer(c_int) function c_gpr_model_train(model, R, E, G, n_obs, &
        n_coords) bind(C, name='gpr_model_train')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R(*), E(*), G(*)
      integer(c_int), value :: n_obs, n_coords
    end function

    integer(c_int) function c_gpr_model_update(model, R, E, G, n_new, &
        n_coords) bind(C, name='gpr_model_update')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R(*), E(*), G(*)
      integer(c_int), value :: n_new, n_coords
    end function

    integer(c_int) function c_gpr_model_predict(model, R_q, E, G, n_coords) &
        bind(C, name='gpr_model_predict')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      real(c_double), intent(out) :: E, G(*)
      integer(c_int), value :: n_coords
    end function

    integer(c_int) function c_gpr_model_predict_variance(model, R_q, vE, &
        vG, n_coords) bind(C, name='gpr_model_predict_variance')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      real(c_double), intent(out) :: vE, vG(*)
      integer(c_int), value :: n_coords
    end function

    integer(c_int) function c_gpr_model_predict_full(model, R_q, E, G, vE, &
        vG, n_coords) bind(C, name='gpr_model_predict_full')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      real(c_double) :: E, G(*), vE, vG(*)
      integer(c_int), value :: n_coords
    end function

    integer(c_int) function c_gpr_model_predict_batch(model, R_q, E, G, vE, &
        vG, n_queries, n_coords) bind(C, name='gpr_model_predict_batch')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      real(c_double) :: E(*), G(*)
      type(c_ptr), value :: vE, vG
      integer(c_int), value :: n_queries, n_coords
    end function

    integer(c_int) function c_gpr_model_predict_hessian_action(model, R_q, &
        v, Hv, n_coords) bind(C, name='gpr_model_predict_hessian_action')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*), v(*)
      real(c_double) :: Hv(*)
      integer(c_int), value :: n_coords
    end function

    integer(c_int) function c_gpr_model_prediction_supported(model, R_q, &
        n_coords, supported) bind(C, name='gpr_model_prediction_supported')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      integer(c_int), value :: n_coords
      integer(c_int) :: supported
    end function
  end interface

  ! =====================================================================
  ! Atoms configuration handle
  ! =====================================================================

  !> Atomic configuration for GP kernel (wraps opaque C handle)
  type, public :: AtomsConfig
    private
    type(c_ptr) :: handle = c_null_ptr
    integer, pointer :: references => null()
  contains
    procedure :: n_moving => atoms_n_moving
    procedure :: n_pairtypes => atoms_n_pairtypes
    procedure :: is_valid => atoms_is_valid
    procedure :: get_handle => atoms_get_handle
    procedure :: release => atoms_release
    procedure, private :: assign => atoms_assign
    generic, public :: assignment(=) => assign
    final     :: atoms_finalize
  end type

  interface AtomsConfig
    module procedure atoms_constructor
  end interface

  ! =====================================================================
  ! C API bindings: posterior-mean derivatives and prefactors (ABI 1.20)
  ! =====================================================================

  interface
    function c_gpr_derivative_options_defaults() result(o) &
        bind(C, name='gpr_derivative_options_defaults')
      import :: DerivativeOptions
      type(DerivativeOptions) :: o
    end function

    integer(c_int) function c_gpr_model_mean_hessian_batch(model, options, &
        R, n_points, n_coords, H, residuals, report) &
        bind(C, name='gpr_model_mean_hessian_batch')
      import :: c_ptr, c_int, c_double, DerivativeOptions, DerivativeReport
      type(c_ptr), value :: model
      type(DerivativeOptions), intent(in) :: options
      real(c_double), intent(in) :: R(*)
      integer(c_int), value :: n_points, n_coords
      real(c_double) :: H(*)
      type(c_ptr), value :: residuals
      type(DerivativeReport) :: report
    end function

    integer(c_int) function c_gpr_model_mean_hessian_batch_checked(model, &
        options, R, R_len, n_points, n_coords, H, H_len, residuals, &
        residuals_len, report) &
        bind(C, name='gpr_model_mean_hessian_batch_checked')
      import :: c_ptr, c_int, c_double, c_size_t, DerivativeOptions, &
          DerivativeReport
      type(c_ptr), value :: model
      type(DerivativeOptions), intent(in) :: options
      real(c_double), intent(in) :: R(*)
      integer(c_size_t), value :: R_len, H_len, residuals_len
      integer(c_int), value :: n_points, n_coords
      real(c_double) :: H(*)
      type(c_ptr), value :: residuals
      type(DerivativeReport) :: report
    end function

    integer(c_int) function c_gpr_model_mean_hessian_action_batch(model, &
        options, R, n_points, n_coords, V, n_vectors, Hv, report) &
        bind(C, name='gpr_model_mean_hessian_action_batch')
      import :: c_ptr, c_int, c_double, DerivativeOptions, DerivativeReport
      type(c_ptr), value :: model
      type(DerivativeOptions), intent(in) :: options
      real(c_double), intent(in) :: R(*), V(*)
      integer(c_int), value :: n_points, n_coords, n_vectors
      real(c_double) :: Hv(*)
      type(DerivativeReport) :: report
    end function

    integer(c_int) function c_gpr_model_mean_hessian_action_batch_checked( &
        model, options, R, R_len, n_points, n_coords, V, V_len, n_vectors, &
        Hv, Hv_len, report) &
        bind(C, name='gpr_model_mean_hessian_action_batch_checked')
      import :: c_ptr, c_int, c_double, c_size_t, DerivativeOptions, &
          DerivativeReport
      type(c_ptr), value :: model
      type(DerivativeOptions), intent(in) :: options
      real(c_double), intent(in) :: R(*), V(*)
      integer(c_size_t), value :: R_len, V_len, Hv_len
      integer(c_int), value :: n_points, n_coords, n_vectors
      real(c_double) :: Hv(*)
      type(DerivativeReport) :: report
    end function

    integer(c_int) function c_gpr_model_hessian_bilinear_covariance(model, &
        options, R, n_points, n_coords, V, n_left, W, n_right, cov, report) &
        bind(C, name='gpr_model_hessian_bilinear_covariance')
      import :: c_ptr, c_int, c_double, DerivativeOptions, DerivativeReport
      type(c_ptr), value :: model
      type(DerivativeOptions), intent(in) :: options
      real(c_double), intent(in) :: R(*), V(*), W(*)
      integer(c_int), value :: n_points, n_coords, n_left, n_right
      real(c_double) :: cov(*)
      type(DerivativeReport) :: report
    end function

    integer(c_int) function c_gpr_model_hessian_bilinear_covariance_checked( &
        model, options, R, R_len, n_points, n_coords, V, V_len, n_left, W, &
        W_len, n_right, cov, cov_len, report) &
        bind(C, name='gpr_model_hessian_bilinear_covariance_checked')
      import :: c_ptr, c_int, c_double, c_size_t, DerivativeOptions, &
          DerivativeReport
      type(c_ptr), value :: model
      type(DerivativeOptions), intent(in) :: options
      real(c_double), intent(in) :: R(*), V(*), W(*)
      integer(c_size_t), value :: R_len, V_len, W_len, cov_len
      integer(c_int), value :: n_points, n_coords, n_left, n_right
      real(c_double) :: cov(*)
      type(DerivativeReport) :: report
    end function

    integer(c_int) function c_gpr_model_hessian_trace_variance(model, &
        options, R, n_points, n_coords, A, var, report) &
        bind(C, name='gpr_model_hessian_trace_variance')
      import :: c_ptr, c_int, c_double, DerivativeOptions, DerivativeReport
      type(c_ptr), value :: model
      type(DerivativeOptions), intent(in) :: options
      real(c_double), intent(in) :: R(*), A(*)
      integer(c_int), value :: n_points, n_coords
      real(c_double) :: var(*)
      type(DerivativeReport) :: report
    end function

    integer(c_int) function c_gpr_model_hessian_trace_variance_checked( &
        model, options, R, R_len, n_points, n_coords, A, A_len, var, &
        var_len, report) &
        bind(C, name='gpr_model_hessian_trace_variance_checked')
      import :: c_ptr, c_int, c_double, c_size_t, DerivativeOptions, &
          DerivativeReport
      type(c_ptr), value :: model
      type(DerivativeOptions), intent(in) :: options
      real(c_double), intent(in) :: R(*), A(*)
      integer(c_size_t), value :: R_len, A_len, var_len
      integer(c_int), value :: n_points, n_coords
      real(c_double) :: var(*)
      type(DerivativeReport) :: report
    end function

    integer(c_int) function c_gpr_model_posterior_variance_batch(model, &
        options, R, n_points, n_coords, var_E, var_G, report) &
        bind(C, name='gpr_model_posterior_variance_batch')
      import :: c_ptr, c_int, c_double, DerivativeOptions, DerivativeReport
      type(c_ptr), value :: model
      type(DerivativeOptions), intent(in) :: options
      real(c_double), intent(in) :: R(*)
      integer(c_int), value :: n_points, n_coords
      real(c_double) :: var_E(*), var_G(*)
      type(DerivativeReport) :: report
    end function

    integer(c_int) function c_gpr_model_posterior_variance_batch_checked( &
        model, options, R, R_len, n_points, n_coords, var_E, var_E_len, &
        var_G, var_G_len, report) &
        bind(C, name='gpr_model_posterior_variance_batch_checked')
      import :: c_ptr, c_int, c_double, c_size_t, DerivativeOptions, &
          DerivativeReport
      type(c_ptr), value :: model
      type(DerivativeOptions), intent(in) :: options
      real(c_double), intent(in) :: R(*)
      integer(c_size_t), value :: R_len, var_E_len, var_G_len
      integer(c_int), value :: n_points, n_coords
      real(c_double) :: var_E(*), var_G(*)
      type(DerivativeReport) :: report
    end function

    integer(c_int) function c_gpr_model_posterior_covariance_batch(model, &
        options, R, n_points, n_coords, cov_out, report) &
        bind(C, name='gpr_model_posterior_covariance_batch')
      import :: c_ptr, c_int, c_double, DerivativeOptions, DerivativeReport
      type(c_ptr), value :: model
      type(DerivativeOptions), intent(in) :: options
      real(c_double), intent(in) :: R(*)
      integer(c_int), value :: n_points, n_coords
      real(c_double) :: cov_out(*)
      type(DerivativeReport) :: report
    end function

    integer(c_int) function c_gpr_model_posterior_covariance_batch_checked( &
        model, options, R, R_len, n_points, n_coords, cov_out, cov_len, &
        report) &
        bind(C, name='gpr_model_posterior_covariance_batch_checked')
      import :: c_ptr, c_int, c_double, c_size_t, DerivativeOptions, &
          DerivativeReport
      type(c_ptr), value :: model
      type(DerivativeOptions), intent(in) :: options
      real(c_double), intent(in) :: R(*)
      integer(c_size_t), value :: R_len, cov_len
      integer(c_int), value :: n_points, n_coords
      real(c_double) :: cov_out(*)
      type(DerivativeReport) :: report
    end function

    integer(c_int) function c_gpr_model_condition_fixed(model, options, &
        R_new, E_new, G_new, n_new, R_query, n_query, n_coords, E, G, var_E, &
        var_G, report) bind(C, name='gpr_model_condition_fixed')
      import :: c_ptr, c_int, c_double, DerivativeOptions, DerivativeReport
      type(c_ptr), value :: model
      type(DerivativeOptions), intent(in) :: options
      real(c_double), intent(in) :: R_new(*), E_new(*), G_new(*), R_query(*)
      integer(c_int), value :: n_new, n_query, n_coords
      real(c_double) :: E(*), G(*), var_E(*), var_G(*)
      type(DerivativeReport) :: report
    end function

    integer(c_int) function c_gpr_model_condition_fixed_checked(model, &
        options, R_new, R_new_len, E_new, E_new_len, G_new, G_new_len, &
        n_new, R_query, R_query_len, n_query, n_coords, E, E_len, G, G_len, &
        var_E, var_E_len, var_G, var_G_len, report) &
        bind(C, name='gpr_model_condition_fixed_checked')
      import :: c_ptr, c_int, c_double, c_size_t, DerivativeOptions, &
          DerivativeReport
      type(c_ptr), value :: model
      type(DerivativeOptions), intent(in) :: options
      real(c_double), intent(in) :: R_new(*), E_new(*), G_new(*), R_query(*)
      integer(c_size_t), value :: R_new_len, E_new_len, G_new_len, &
          R_query_len, E_len, G_len, var_E_len, var_G_len
      integer(c_int), value :: n_new, n_query, n_coords
      real(c_double) :: E(*), G(*), var_E(*), var_G(*)
      type(DerivativeReport) :: report
    end function

    integer(c_int) function c_gpr_model_condition_fixed_hessian(model, &
        options, R_new, E_new, G_new, n_new, H_new, hvp, user_data, R_query, &
        n_query, n_coords, E, G, var_E, var_G, report) &
        bind(C, name='gpr_model_condition_fixed_hessian')
      import :: c_ptr, c_funptr, c_int, c_double, DerivativeOptions, &
          DerivativeReport
      type(c_ptr), value :: model, H_new, user_data
      type(c_funptr), value :: hvp
      type(DerivativeOptions), intent(in) :: options
      real(c_double), intent(in) :: R_new(*), E_new(*), G_new(*), R_query(*)
      integer(c_int), value :: n_new, n_query, n_coords
      real(c_double) :: E(*), G(*), var_E(*), var_G(*)
      type(DerivativeReport) :: report
    end function

    integer(c_int) function c_gpr_model_condition_fixed_hessian_checked( &
        model, options, R_new, R_new_len, E_new, E_new_len, G_new, &
        G_new_len, n_new, H_new, H_new_len, hvp, user_data, R_query, &
        R_query_len, n_query, n_coords, E, E_len, G, G_len, var_E, &
        var_E_len, var_G, var_G_len, report) &
        bind(C, name='gpr_model_condition_fixed_hessian_checked')
      import :: c_ptr, c_funptr, c_int, c_double, c_size_t, &
          DerivativeOptions, DerivativeReport
      type(c_ptr), value :: model, H_new, user_data
      type(c_funptr), value :: hvp
      type(DerivativeOptions), intent(in) :: options
      real(c_double), intent(in) :: R_new(*), E_new(*), G_new(*), R_query(*)
      integer(c_size_t), value :: R_new_len, E_new_len, G_new_len, &
          H_new_len, R_query_len, E_len, G_len, var_E_len, var_G_len
      integer(c_int), value :: n_new, n_query, n_coords
      real(c_double) :: E(*), G(*), var_E(*), var_G(*)
      type(DerivativeReport) :: report
    end function

    function c_gpr_htst_options_defaults() result(o) &
        bind(C, name='gpr_htst_options_defaults')
      import :: HTSTOptions
      type(HTSTOptions) :: o
    end function

    integer(c_int) function c_gpr_htst_half_from_hessian(options, masses, &
        n_masses, H, x, n_coords, kind, frequencies, half) &
        bind(C, name='gpr_htst_half_from_hessian')
      import :: c_ptr, c_int, c_double, HTSTOptions, HTSTHalf
      type(HTSTOptions), intent(in) :: options
      type(c_ptr), value :: masses, frequencies
      integer(c_int), value :: n_masses, n_coords, kind
      real(c_double), intent(in) :: H(*), x(*)
      type(HTSTHalf) :: half
    end function

    integer(c_int) function c_gpr_htst_half_from_hessian_checked(options, &
        masses, masses_len, n_masses, H, H_len, x, x_len, n_coords, kind, &
        frequencies, frequencies_len, half) &
        bind(C, name='gpr_htst_half_from_hessian_checked')
      import :: c_ptr, c_int, c_double, c_size_t, HTSTOptions, HTSTHalf
      type(HTSTOptions), intent(in) :: options
      type(c_ptr), value :: masses, frequencies
      integer(c_size_t), value :: masses_len, H_len, x_len, frequencies_len
      integer(c_int), value :: n_masses, n_coords, kind
      real(c_double), intent(in) :: H(*), x(*)
      type(HTSTHalf) :: half
    end function

    integer(c_int) function c_gpr_htst_half(model, oracle, user_data, &
        options, masses, n_masses, x, n_coords, kind, frequencies, measured, &
        half) bind(C, name='gpr_htst_half')
      import :: c_ptr, c_funptr, c_int, c_double, HTSTOptions, HTSTHalf
      type(c_ptr), value :: model, user_data, masses, frequencies, measured
      type(c_funptr), value :: oracle
      type(HTSTOptions), intent(in) :: options
      integer(c_int), value :: n_masses, n_coords, kind
      real(c_double), intent(in) :: x(*)
      type(HTSTHalf) :: half
    end function

    integer(c_int) function c_gpr_htst_half_checked(model, oracle, &
        user_data, options, masses, masses_len, n_masses, x, x_len, &
        n_coords, kind, frequencies, frequencies_len, measured, &
        measured_len, half) bind(C, name='gpr_htst_half_checked')
      import :: c_ptr, c_funptr, c_int, c_double, c_size_t, HTSTOptions, &
          HTSTHalf
      type(c_ptr), value :: model, user_data, masses, frequencies, measured
      type(c_funptr), value :: oracle
      type(HTSTOptions), intent(in) :: options
      integer(c_size_t), value :: masses_len, x_len, frequencies_len, &
          measured_len
      integer(c_int), value :: n_masses, n_coords, kind
      real(c_double), intent(in) :: x(*)
      type(HTSTHalf) :: half
    end function

    integer(c_int) function c_gpr_htst_ln_prefactor(minimum, saddle, ln_nu, &
        ln_nu_std) bind(C, name='gpr_htst_ln_prefactor')
      import :: c_int, c_double, HTSTHalf
      type(HTSTHalf), intent(in) :: minimum, saddle
      real(c_double) :: ln_nu, ln_nu_std
    end function

    integer(c_int) function c_gpr_request_prefactor(options, masses, &
        n_masses) bind(C, name='gpr_request_prefactor')
      import :: c_ptr, c_int
      type(c_ptr), value :: options, masses
      integer(c_int), value :: n_masses
    end function

    integer(c_int) function c_gpr_search_prefactor(point, half, &
        frequencies, measured, n_coords) bind(C, name='gpr_search_prefactor')
      import :: c_ptr, c_int, HTSTHalf
      integer(c_int), value :: point, n_coords
      type(HTSTHalf) :: half
      type(c_ptr), value :: frequencies, measured
    end function

    integer(c_int) function c_gpr_search_prefactor_checked(point, half, &
        frequencies, frequencies_len, measured, measured_len, n_coords) &
        bind(C, name='gpr_search_prefactor_checked')
      import :: c_ptr, c_int, c_size_t, HTSTHalf
      integer(c_int), value :: point, n_coords
      type(HTSTHalf) :: half
      type(c_ptr), value :: frequencies, measured
      integer(c_size_t), value :: frequencies_len, measured_len
    end function

    integer(c_int) function c_gpr_neb_result_prefactor(result, point, half, &
        frequencies, measured, n_coords) &
        bind(C, name='gpr_neb_result_prefactor')
      import :: c_ptr, c_int, HTSTHalf
      type(c_ptr), value :: result, frequencies, measured
      integer(c_int), value :: point, n_coords
      type(HTSTHalf) :: half
    end function

    integer(c_int) function c_gpr_neb_result_prefactor_checked(result, &
        point, half, frequencies, frequencies_len, measured, measured_len, &
        n_coords) bind(C, name='gpr_neb_result_prefactor_checked')
      import :: c_ptr, c_int, c_size_t, HTSTHalf
      type(c_ptr), value :: result, frequencies, measured
      integer(c_int), value :: point, n_coords
      integer(c_size_t), value :: frequencies_len, measured_len
      type(HTSTHalf) :: half
    end function
  end interface

  ! =====================================================================
  ! GP/TP model handle
  ! =====================================================================

  !> Gaussian/Student-t process model (wraps opaque C handle)
  type, public :: GPModel
    private
    type(c_ptr) :: handle = c_null_ptr
    integer, pointer :: references => null()
  contains
    procedure :: init => gpmodel_init
    procedure :: train => gpmodel_train
    procedure :: train_marginal_likelihood => gpmodel_train_marginal_likelihood
    procedure :: update => gpmodel_update
    procedure :: append_fixed => gpmodel_append_fixed
    procedure :: calibrate_forces => gpmodel_calibrate_forces
    procedure :: calibrate_loo => gpmodel_calibrate_loo
    procedure :: predict => gpmodel_predict
    procedure :: predict_variance => gpmodel_predict_variance
    procedure :: predict_full => gpmodel_predict_full
    procedure :: predict_batch => gpmodel_predict_batch
    procedure :: predict_hessian => gpmodel_predict_hessian
    procedure :: predict_hessian_action => gpmodel_predict_hessian_action
    procedure :: prediction_supported => gpmodel_prediction_supported
    procedure :: prediction_factors => gpmodel_prediction_factors
    procedure :: fit_iterations => gpmodel_fit_iterations
    procedure :: fit_restarts => gpmodel_fit_restarts
    procedure :: fit_stop_reason => gpmodel_fit_stop_reason
    procedure :: fit_kept => gpmodel_fit_kept
    procedure :: set_rff_features => gpmodel_set_rff_features
    procedure :: get_rff_selection => gpmodel_get_rff_selection
    procedure :: set_rigid_null_deflation => gpmodel_set_rigid_null_deflation
    procedure :: get_rigid_null_deflation => gpmodel_get_rigid_null_deflation
    procedure :: set_fit_rows => gpmodel_set_fit_rows
    procedure :: get_fit_rows => gpmodel_get_fit_rows
    procedure :: set_prior_mean_potential => &
        gpmodel_set_prior_mean_potential
    procedure :: predict_energy_variance_interval => &
        gpmodel_predict_energy_variance_interval
    procedure :: noise_floor_report => gpmodel_noise_floor_report
    procedure :: mean_hessian_batch => gpmodel_mean_hessian_batch
    procedure :: mean_hessian_action_batch => gpmodel_mean_hessian_action_batch
    procedure :: hessian_bilinear_covariance => &
        gpmodel_hessian_bilinear_covariance
    procedure :: hessian_trace_variance => gpmodel_hessian_trace_variance
    procedure :: posterior_variance_batch => gpmodel_posterior_variance_batch
    procedure :: posterior_covariance_batch => &
        gpmodel_posterior_covariance_batch
    procedure :: condition_fixed => gpmodel_condition_fixed
    procedure :: condition_fixed_hessian => gpmodel_condition_fixed_hessian
    procedure :: model_type => gpmodel_model_type
    procedure :: n_lengthscales => gpmodel_n_lengthscales
    procedure :: get_lengthscales => gpmodel_get_lengthscales
    procedure :: set_lengthscales => gpmodel_set_lengthscales
    procedure :: get_magn_sigma2 => gpmodel_get_magn_sigma2
    procedure :: set_magn_sigma2 => gpmodel_set_magn_sigma2
    procedure :: get_sigma2 => gpmodel_get_sigma2
    procedure :: set_sigma2 => gpmodel_set_sigma2
    procedure :: get_jitter => gpmodel_get_jitter
    procedure :: set_hssvd_backend => gpmodel_set_hssvd_backend
    procedure :: get_hssvd_backend => gpmodel_get_hssvd_backend
    procedure :: get_alpha => gpmodel_get_alpha
    procedure :: n_observations => gpmodel_n_observations
    procedure :: tp_prefactor => gpmodel_tp_prefactor
    procedure :: is_valid => gpmodel_is_valid
    procedure :: release => gpmodel_release
    procedure, private :: assign => gpmodel_assign
    generic, public :: assignment(=) => assign
    final     :: gpmodel_finalize
  end type

  interface GPModel
    module procedure gpmodel_constructor
  end interface

  ! =====================================================================
  ! NEB result handle
  ! =====================================================================

  !> NEB result (wraps opaque C handle with path data)
  type, public :: NEBResult
    private
    type(c_ptr) :: handle = c_null_ptr
    integer, pointer :: references => null()
  contains
    procedure :: converged => neb_converged
    procedure :: oracle_calls => neb_oracle_calls
    procedure :: barrier => neb_barrier
    procedure :: n_images => neb_n_images
    procedure :: image_energy => neb_image_energy
    procedure :: image_positions => neb_image_positions
    procedure :: convergence_status => neb_convergence_status
    procedure :: outer_iterations => neb_outer_iterations
    procedure :: energies => neb_energies
    procedure :: max_energy_image => neb_max_energy_image
    procedure :: report => neb_report
    procedure :: prefactor => neb_prefactor
    procedure :: is_valid => neb_is_valid
    procedure :: release => neb_release
    procedure, private :: assign => neb_assign
    generic, public :: assignment(=) => assign
    final     :: neb_finalize
  end type

  ! =====================================================================
  ! Potential handle
  ! =====================================================================

  !> Force-evaluation wrapper handle (wraps opaque gpr_potential_t)
  type, public :: PotentialHandle
    private
    type(c_ptr) :: handle = c_null_ptr
    integer, pointer :: references => null()
  contains
    procedure :: force => pot_force
    procedure :: force_with_uncertainty => pot_force_with_uncertainty
    procedure :: is_valid => pot_is_valid
    procedure :: get_handle => pot_get_handle
    procedure :: release => pot_release
    procedure, private :: assign => pot_assign
    generic, public :: assignment(=) => assign
    final     :: pot_finalize
  end type

  ! =====================================================================
  ! Free-energy surrogate handle (ABI 1.23)
  ! =====================================================================

  !> Gaussian process over a free energy F(s) on collective variables.
  !> Point arrays are s(dimension, n): one column per point.
  type, public :: FESSurrogate
    private
    type(c_ptr) :: handle = c_null_ptr
    integer, pointer :: references => null()
  contains
    procedure :: dimension => fes_dimension
    procedure :: n_observations => fes_n_observations
    procedure :: train => fes_train
    procedure :: predict => fes_predict
    procedure :: rate_path => fes_rate_path
    procedure :: is_valid => fes_is_valid
    procedure :: get_handle => fes_get_handle
    procedure :: release => fes_release
    procedure, private :: assign => fes_assign
    generic, public :: assignment(=) => assign
    final     :: fes_finalize
  end type

  interface FESSurrogate
    module procedure fes_constructor
  end interface

  interface
    type(c_ptr) function c_gpr_fes_create(dimension, model_config, fes_config, &
        grad_noise_var, grad_noise_var_len) bind(C, name='gpr_fes_create')
      import :: c_ptr, c_int, c_size_t, ModelConfig, FESConfig
      integer(c_int), value :: dimension
      type(ModelConfig), intent(in) :: model_config
      type(FESConfig), intent(in) :: fes_config
      type(c_ptr), value :: grad_noise_var
      integer(c_size_t), value :: grad_noise_var_len
    end function
  end interface

  ! =====================================================================
  ! Public module procedures
  ! =====================================================================

  public :: gpr_lj_energy
  public :: gpr_muller_brown_energy
  public :: gpr_leps_energy
  public :: gpr_oracle_lj, gpr_oracle_muller_brown, gpr_oracle_leps

  ! Version, ABI and errors
  public :: gpr_version_string, gpr_build_report, gpr_error_message
  public :: gpr_last_error_message
  public :: gpr_last_error
  public :: gpr_check_abi
  public :: gpr_version_components, gpr_abi_version
  public :: gpr_status_name, gpr_last_status

  ! Build and runtime introspection
  public :: gpr_backend_name, gpr_backend_requires_mpi
  public :: gpr_mpi_initialized, gpr_mpi_world_rank, gpr_mpi_world_size
  public :: gpr_omp_max_threads, gpr_set_tile_threads, gpr_tile_threads

  ! Runtime configuration and train-phase timers
  public :: gpr_set_linalg_threads
  public :: gpr_set_training_product, gpr_training_product_configured
  public :: gpr_check_model_package
  public :: gpr_train_phase_reset, gpr_train_phase_read
  public :: gpr_train_phase_read_leaves

  ! Potential wrappers
  public :: gpr_potential_from_force, gpr_potential_from_force_with_uncertainty
  public :: gpr_potential_from_name

  ! Searches
  public :: gpr_neb_search, gpr_dimer_search, gpr_minimize
  public :: gpr_minimize_potential
  public :: gpr_minimize_request_max_inner_steps
  public :: gpr_dimer_search_potential, gpr_dimer_search_raw
  public :: gpr_neb_search_potential
  public :: gpr_neb_search_local, gpr_neb_search_local_potential
  public :: gpr_neb_search_periodic, gpr_neb_search_periodic_potential
  public :: gpr_neb_request_index_certificate, gpr_neb_request_sidpp
  public :: gpr_neb_request_vibrational_stencil
  public :: gpr_neb_request_rgmin_method, gpr_neb_request_restart
  public :: gpr_neb_search_gp, gpr_neb_search_gp_potential, gpr_ocineb_search
  public :: gpr_atoms_config_defaults, gpr_atoms_simple
  public :: gpr_dimer_config_defaults, gpr_model_config_defaults
  public :: gpr_training_config_defaults
  public :: gpr_neb_config_defaults, gpr_minimize_config_defaults
  public :: gpr_ocineb_config_defaults, gpr_local_band_config_defaults
  public :: gpr_periodic_band_config_defaults
  public :: fes_config_defaults, fes_rate_config_defaults
  public :: fes_noise_from_weights

  ! Posterior-mean derivatives and harmonic prefactors (ABI 1.20)
  public :: gpr_derivative_options_defaults
  public :: gpr_htst_options_defaults, gpr_htst_half_from_hessian
  public :: gpr_htst_half, gpr_htst_ln_prefactor
  public :: gpr_request_prefactor, gpr_search_prefactor

contains

  ! ===================================================================
  ! AtomsConfig implementation
  ! ===================================================================

  !> Atoms configuration of n_atoms atoms. Without the optional arrays the
  !> atoms are identical and all move. is_frozen marks fixed atoms,
  !> atom_types gives dense type indices (0, 1, ...) for the kernel's pair
  !> types, atomic_nrs the atomic numbers, positions (3*n_atoms) the
  !> reference positions, and actdist_fro the radius within which frozen
  !> atoms enter the GP kernel of the GP NEB searches (0: 30.3 Angstrom).
  !> A failure returns an invalid handle, with stat and errmsg as in the
  !> intrinsic statements.
  function atoms_constructor(n_atoms, is_frozen, atom_types, atomic_nrs, &
      positions, actdist_fro, stat, errmsg) result(self)
    integer, intent(in) :: n_atoms
    logical, intent(in), optional :: is_frozen(:)
    integer, intent(in), optional :: atom_types(:), atomic_nrs(:)
    real(c_double), intent(in), optional :: positions(:)
    real(c_double), intent(in), optional :: actdist_fro
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(AtomsConfig) :: self
    type(AtomsDescriptor) :: descriptor
    integer(c_int), allocatable, target :: frozen_c(:), types_c(:), z_c(:)
    real(c_double), allocatable, target :: positions_c(:)
    integer(c_int) :: rc

    if (.not. (present(is_frozen) .or. present(atom_types) .or. &
        present(atomic_nrs) .or. present(positions) .or. &
        present(actdist_fro))) then
      self%handle = c_gpr_atoms_create_simple(int(n_atoms, c_int))
    else
      descriptor%n_atoms_total = int(n_atoms, c_int)
      if (present(is_frozen)) then
        if (size(is_frozen) /= n_atoms) then
          call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
              'AtomsConfig: is_frozen needs n_atoms entries')
          return
        end if
        allocate(frozen_c(n_atoms))
        frozen_c = merge(1_c_int, 0_c_int, is_frozen)
        descriptor%is_frozen = c_loc(frozen_c)
      end if
      if (present(atom_types)) then
        if (size(atom_types) /= n_atoms) then
          call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
              'AtomsConfig: atom_types needs n_atoms entries')
          return
        end if
        types_c = int(atom_types, c_int)
        descriptor%atom_types = c_loc(types_c)
      end if
      if (present(atomic_nrs)) then
        if (size(atomic_nrs) /= n_atoms) then
          call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
              'AtomsConfig: atomic_nrs needs n_atoms entries')
          return
        end if
        z_c = int(atomic_nrs, c_int)
        descriptor%atomic_nrs = c_loc(z_c)
      end if
      if (present(positions)) then
        if (size(positions) /= 3 * n_atoms) then
          call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
              'AtomsConfig: positions needs 3*n_atoms entries')
          return
        end if
        positions_c = positions
        descriptor%positions = c_loc(positions_c)
      end if
      if (present(actdist_fro)) descriptor%actdist_fro = actdist_fro
      self%handle = c_gpr_atoms_create(descriptor)
    end if
    if (c_associated(self%handle)) then
      allocate(self%references, source=1)
      rc = GPR_SUCCESS
    else
      rc = failed_status()
    end if
    call report_status(rc, stat, errmsg)
  end function

  function atoms_n_moving(self) result(n)
    class(AtomsConfig), intent(in) :: self
    integer :: n
    n = int(c_gpr_atoms_n_moving(self%handle))
  end function

  function atoms_n_pairtypes(self) result(n)
    class(AtomsConfig), intent(in) :: self
    integer :: n
    n = int(c_gpr_atoms_n_pairtypes(self%handle))
  end function

  function atoms_is_valid(self) result(valid)
    class(AtomsConfig), intent(in) :: self
    logical :: valid
    valid = c_associated(self%handle)
  end function

  function atoms_get_handle(self) result(h)
    class(AtomsConfig), intent(in) :: self
    type(c_ptr) :: h
    h = self%handle
  end function

  !> Assignment shares the handle; each wrapper releases its own reference.
  impure elemental subroutine atoms_assign(self, other)
    class(AtomsConfig), intent(inout) :: self
    type(AtomsConfig), intent(in) :: other
    type(c_ptr) :: handle
    integer, pointer :: references

    if (associated(self%references, other%references)) return
    handle = other%handle
    references => other%references
    if (associated(references)) references = references + 1
    call self%release()
    self%handle = handle
    self%references => references
  end subroutine

  subroutine atoms_release(self)
    class(AtomsConfig), intent(inout) :: self
    if (associated(self%references)) then
      self%references = self%references - 1
      if (self%references == 0) then
        call c_gpr_atoms_destroy(self%handle)
        deallocate(self%references)
      end if
    end if
    self%handle = c_null_ptr
    nullify(self%references)
  end subroutine

  impure elemental subroutine atoms_finalize(self)
    type(AtomsConfig), intent(inout) :: self
    call self%release()
  end subroutine

  ! ===================================================================
  ! GPModel implementation
  ! ===================================================================

  !> Create a GP or TP model
  function gpmodel_constructor(model_type) result(self)
    integer(c_int), intent(in) :: model_type
    type(GPModel) :: self

    self%handle = c_gpr_model_create(model_type)
    if (c_associated(self%handle)) allocate(self%references, source=1)
  end function

  !> Initialize model with configuration and atom setup
  subroutine gpmodel_init(self, config, atoms, ierr)
    class(GPModel), intent(inout) :: self
    type(ModelConfig), intent(in) :: config
    type(AtomsConfig), intent(in) :: atoms
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_init(self%handle, config, atoms%handle)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Train model on observations. R and G hold n_obs * n_coords values, E
  !> holds n_obs; a shorter array is refused with GPR_ERR_INVALID_ARG.
  subroutine gpmodel_train(self, R, E, G, n_obs, n_coords, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R(:), E(:), G(:)
    integer, intent(in) :: n_obs, n_coords
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_train_checked(self%handle, &
        R, size(R, kind=c_size_t), E, size(E, kind=c_size_t), &
        G, size(G, kind=c_size_t), int(n_obs, c_int), int(n_coords, c_int))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Fit all rows by prior-free Gaussian marginal likelihood. The report and
  !> lengthscales are unchanged when an extent check rejects the call.
  subroutine gpmodel_train_marginal_likelihood(self, R, E, G, n_obs, &
      n_coords, report, lengthscales, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R(:), E(:), G(:)
    integer, intent(in) :: n_obs, n_coords
    type(MarginalLikelihoodReport) :: report
    real(c_double), contiguous :: lengthscales(:)
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_train_marginal_likelihood_checked(self%handle, &
        R, size(R, kind=c_size_t), E, size(E, kind=c_size_t), &
        G, size(G, kind=c_size_t), int(n_obs, c_int), int(n_coords, c_int), &
        report, lengthscales, size(lengthscales, kind=c_size_t))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Add observations and retrain. The array extents are checked as in train.
  subroutine gpmodel_update(self, R, E, G, n_new, n_coords, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R(:), E(:), G(:)
    integer, intent(in) :: n_new, n_coords
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_update_checked(self%handle, &
        R, size(R, kind=c_size_t), E, size(E, kind=c_size_t), &
        G, size(G, kind=c_size_t), int(n_new, c_int), int(n_coords, c_int))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Append rows without changing fitted hyperparameters or refactorizing.
  subroutine gpmodel_append_fixed(self, R, E, G, n_new, n_coords, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R(:), E(:), G(:)
    integer, intent(in) :: n_new, n_coords
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_append_fixed_checked(self%handle, &
        R, size(R, kind=c_size_t), E, size(E, kind=c_size_t), &
        G, size(G, kind=c_size_t), int(n_new, c_int), int(n_coords, c_int))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Calibrate latent force marginals against held-out true gradients.
  subroutine gpmodel_calibrate_forces(self, R, G_true, n_holdout, n_coords, &
      nominal_probability, report, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R(:), G_true(:)
    integer, intent(in) :: n_holdout, n_coords
    real(c_double), intent(in) :: nominal_probability
    type(CalibrationReport) :: report
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_calibrate_forces_checked(self%handle, &
        R, size(R, kind=c_size_t), G_true, size(G_true, kind=c_size_t), &
        int(n_holdout, c_int), int(n_coords, c_int), nominal_probability, &
        report)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Calibrate all fitted training channels by closed-form leave-one-out
  !> prediction without changing the model.
  subroutine gpmodel_calibrate_loo(self, nominal_probability, report, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in) :: nominal_probability
    type(CalibrationReport) :: report
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_calibrate_loo_checked(self%handle, nominal_probability, &
        report)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Predict energy and gradient at a query point. R_query and G_out hold
  !> n_coords values.
  subroutine gpmodel_predict(self, R_query, E_out, G_out, n_coords, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R_query(:)
    real(c_double), intent(out) :: E_out
    real(c_double), intent(out), contiguous :: G_out(:)
    integer, intent(in) :: n_coords
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_predict_checked(self%handle, &
        R_query, size(R_query, kind=c_size_t), E_out, &
        G_out, size(G_out, kind=c_size_t), int(n_coords, c_int))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Predict variance at a query point. R_query and var_G hold n_coords
  !> values.
  subroutine gpmodel_predict_variance(self, R_query, var_E, var_G, n_coords, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R_query(:)
    real(c_double), intent(out) :: var_E
    real(c_double), intent(out), contiguous :: var_G(:)
    integer, intent(in) :: n_coords
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_predict_variance_checked(self%handle, &
        R_query, size(R_query, kind=c_size_t), var_E, &
        var_G, size(var_G, kind=c_size_t), int(n_coords, c_int))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Predict energy, gradient and their variances at a query point
  ! No INTENT on the outputs: an error leaves them unchanged.
  subroutine gpmodel_predict_full(self, R_query, E_out, G_out, var_E, var_G, &
      n_coords, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R_query(:)
    real(c_double) :: E_out, var_E
    real(c_double), contiguous :: G_out(:), var_G(:)
    integer, intent(in) :: n_coords
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_predict_full_checked(self%handle, &
        R_query, size(R_query, kind=c_size_t), E_out, &
        G_out, size(G_out, kind=c_size_t), var_E, &
        var_G, size(var_G, kind=c_size_t), int(n_coords, c_int))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Predict at n_queries points stored one after another in R_queries.
  !> var_E (n_queries) and var_G (n_queries*n_coords) are optional.
  subroutine gpmodel_predict_batch(self, R_queries, E_out, G_out, n_queries, &
      n_coords, ierr, var_E, var_G)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R_queries(:)
    real(c_double), contiguous :: E_out(:), G_out(:)
    integer, intent(in) :: n_queries, n_coords
    integer, intent(out), optional :: ierr
    real(c_double), intent(inout), optional, target, contiguous :: var_E(:)
    real(c_double), intent(inout), optional, target, contiguous :: var_G(:)
    type(c_ptr) :: pvE, pvG
    integer(c_size_t) :: nvE, nvG
    integer(c_int) :: rc

    pvE = c_null_ptr
    pvG = c_null_ptr
    nvE = 0_c_size_t
    nvG = 0_c_size_t
    if (present(var_E)) then
      pvE = c_loc(var_E)
      nvE = size(var_E, kind=c_size_t)
    end if
    if (present(var_G)) then
      pvG = c_loc(var_G)
      nvG = size(var_G, kind=c_size_t)
    end if
    rc = c_gpr_model_predict_batch_checked(self%handle, &
        R_queries, size(R_queries, kind=c_size_t), &
        E_out, size(E_out, kind=c_size_t), &
        G_out, size(G_out, kind=c_size_t), pvE, nvE, pvG, nvG, &
        int(n_queries, c_int), int(n_coords, c_int))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Apply the posterior-mean Hessian to v. All arrays hold n_coords values.
  subroutine gpmodel_predict_hessian_action(self, R_query, v, Hv_out, &
      n_coords, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R_query(:), v(:)
    real(c_double), contiguous :: Hv_out(:)
    integer, intent(in) :: n_coords
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_predict_hessian_action_checked(self%handle, &
        R_query, size(R_query, kind=c_size_t), &
        v, size(v, kind=c_size_t), Hv_out, size(Hv_out, kind=c_size_t), &
        int(n_coords, c_int))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Certified energy-variance intervals for n_queries contiguous points (ABI 1.14).
  subroutine gpmodel_predict_energy_variance_interval(self, R_queries, &
      n_queries, n_coords, lower, upper, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R_queries(:)
    integer, intent(in) :: n_queries, n_coords
    real(c_double), contiguous :: lower(:), upper(:)
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_predict_energy_variance_interval_checked(self%handle, &
        R_queries, size(R_queries, kind=c_size_t), int(n_queries, c_int), &
        int(n_coords, c_int), lower, size(lower, kind=c_size_t), upper, &
        size(upper, kind=c_size_t))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Condition-floored noise and certificate gap of the trained model (ABI 1.14).
  subroutine gpmodel_noise_floor_report(self, report, ierr)
    class(GPModel), intent(in) :: self
    type(NoiseFloorReport), intent(out) :: report
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_get_noise_floor_report(self%handle, report)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Report whether the model's own kernel-support rule admits R_query.
  subroutine gpmodel_prediction_supported(self, R_query, n_coords, supported, &
      ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R_query(:)
    integer, intent(in) :: n_coords
    logical :: supported
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc, value

    value = 0_c_int
    rc = c_gpr_model_prediction_supported_checked(self%handle, &
        R_query, size(R_query, kind=c_size_t), int(n_coords, c_int), value)
    if (rc == GPR_SUCCESS) then
      supported = value /= 0_c_int
    else if (.not. present(ierr)) then
      supported = .false.
    end if
    call report_status(rc, ierr)
  end subroutine

  !> Posterior-mean Hessian (n_coords x n_coords, symmetric) at R_query.
  subroutine gpmodel_predict_hessian(self, R_query, H_out, n_coords, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R_query(:)
    real(c_double), intent(out), contiguous :: H_out(:)
    integer, intent(in) :: n_coords
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_predict_hessian_checked(self%handle, &
        R_query, size(R_query, kind=c_size_t), &
        H_out, size(H_out, kind=c_size_t), int(n_coords, c_int))
    if (rc /= GPR_SUCCESS) H_out = 0.0_c_double
    call report_status(rc, ierr)
  end subroutine

  !> Factors of one trained energy prediction.
  subroutine gpmodel_prediction_factors(self, R_query, n_coords, energy, &
      scale, mean, kstar, weights, order, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R_query(:)
    integer, intent(in) :: n_coords
    real(c_double), intent(out) :: energy, scale, mean
    real(c_double), intent(out), contiguous :: kstar(:), weights(:)
    integer, intent(out) :: order
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc, c_order, cap

    energy = 0.0_c_double
    scale = 0.0_c_double
    mean = 0.0_c_double
    kstar = 0.0_c_double
    weights = 0.0_c_double
    order = 0
    cap = int(min(size(kstar), size(weights)), c_int)
    if (n_coords <= 0 .or. size(R_query) < n_coords .or. cap <= 0) then
      rc = GPR_ERR_INVALID_ARG
    else
      c_order = 0_c_int
      rc = c_gpr_model_prediction_factors(self%handle, R_query, &
          int(n_coords, c_int), energy, scale, mean, kstar, weights, cap, &
          c_order)
      if (rc == GPR_SUCCESS) then
        order = int(c_order)
      else
        energy = 0.0_c_double
        scale = 0.0_c_double
        mean = 0.0_c_double
        kstar = 0.0_c_double
        weights = 0.0_c_double
      end if
    end if
    call report_status(rc, ierr)
  end subroutine

  !> Optimizer iterations the last train ran, or -1 if missing. The count is
  !> rgmin's SCG steps plus the L-BFGS fallback steps that finish a stalled
  !> rgmin SCG fit. An INLA train counts the Newton steps of that mode search
  !> instead. A chemistry-factorized grid that selects a scale reports zero
  !> rgmin steps. An atomic-environment fit reports that optimizer's steps.
  function gpmodel_fit_iterations(self) result(iters)
    class(GPModel), intent(in) :: self
    integer :: iters
    iters = int(c_gpr_model_fit_iterations(self%handle))
  end function

  !> Restarts the last train needed: 1 after a restarted marginal-likelihood
  !> fit, otherwise 0.
  ! INTENT(INOUT) preserves the caller value when C rejects the handle.
  subroutine gpmodel_fit_restarts(self, restarts, ierr)
    class(GPModel), intent(in) :: self
    integer, intent(inout) :: restarts
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc, c_restarts

    rc = c_gpr_model_fit_restarts(self%handle, c_restarts)
    if (rc == GPR_SUCCESS) restarts = int(c_restarts)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Why the last train stopped: "budget" when an rgmin fit exhausts its
  !> iteration budget, "library" when it does not. An INLA train uses those
  !> two words for its Newton search: "budget" when the search uses its step
  !> cap without meeting its gradient tolerance, and "library" otherwise: the
  !> gradient test stopped it, or it failed before the cap. A
  !> chemistry-factorized grid that selects a scale reports "library". An
  !> atomic-environment fit reports "budget" or "library" for that optimizer.
  !> "restored scg point" when
  !> a rejected L-BFGS fallback restores the SCG point, "wall-clock limit"
  !> when the wall is already spent, "non-finite marginal likelihood" when a
  !> failed fit keeps a non-finite input marginal likelihood, "unset" before
  !> any train, and "missing" for a NULL handle.
  function gpmodel_fit_stop_reason(self) result(reason)
    class(GPModel), intent(in) :: self
    character(len=:), allocatable :: reason
    reason = from_c_string(c_gpr_model_fit_stop_reason(self%handle))
  end function

  !> A train that installed a posterior and kept its length scales.
  !> failed is 1 when the fit did not converge. reason is the stop string.
  !> likelihood is the last raw marginal likelihood. lengthscales receives
  !> the scales that were kept and must have n_lengthscales entries.
  subroutine gpmodel_fit_kept(self, failed, reason, likelihood, lengthscales, &
      ierr)
    class(GPModel), intent(in) :: self
    integer, intent(inout) :: failed
    character(len=:), allocatable, intent(out) :: reason
    real(c_double), intent(inout) :: likelihood
    real(c_double), intent(inout) :: lengthscales(:)
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc, c_failed
    type(c_ptr) :: c_reason
    real(c_double) :: c_likelihood

    reason = ''
    rc = c_gpr_model_fit_kept(self%handle, c_failed, c_reason, c_likelihood, &
        lengthscales, int(size(lengthscales), c_int))
    if (rc == GPR_SUCCESS) then
      failed = int(c_failed)
      reason = from_c_string(c_reason)
      likelihood = c_likelihood
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Configure the random-feature count or automatic held-out selection (-1).
  subroutine gpmodel_set_rff_features(self, n_features, force_tol_fraction, &
      ierr)
    class(GPModel), intent(inout) :: self
    integer, intent(in) :: n_features
    real(c_double), intent(in), optional :: force_tol_fraction
    integer, intent(out), optional :: ierr
    real(c_double) :: frac
    integer(c_int) :: rc

    frac = 0.0d0
    if (present(force_tol_fraction)) frac = force_tol_fraction
    rc = c_gpr_model_set_rff_features(self%handle, int(n_features, c_int), &
        frac)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Copy the stored held-out random-feature selection report.
  subroutine gpmodel_get_rff_selection(self, selection, ierr)
    class(GPModel), intent(in) :: self
    type(RFFSelection), intent(out) :: selection
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    selection = RFFSelection()
    rc = c_gpr_model_get_rff_selection(self%handle, selection)
    call report_status(rc, ierr)
  end subroutine

  !> Enable or disable rigid-motion nullspace deflation on training
  !> factorizations.
  subroutine gpmodel_set_rigid_null_deflation(self, enabled, ierr)
    class(GPModel), intent(inout) :: self
    logical, intent(in) :: enabled
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc, flag

    if (enabled) then
      flag = 1_c_int
    else
      flag = 0_c_int
    end if
    rc = c_gpr_model_set_rigid_null_deflation(self%handle, flag)
    call report_status(rc, ierr)
  end subroutine

  !> Query whether rigid-motion nullspace deflation is enabled.
  function gpmodel_get_rigid_null_deflation(self, ierr) result(enabled)
    class(GPModel), intent(in) :: self
    integer, intent(out), optional :: ierr
    logical :: enabled
    integer(c_int) :: rc, out_flag

    out_flag = 0_c_int
    rc = c_gpr_model_get_rigid_null_deflation(self%handle, out_flag)
    enabled = (rc == GPR_SUCCESS .and. out_flag /= 0_c_int)
    call report_status(rc, ierr)
  end function

  !> Set how many training observations the hyperparameter fit uses at most.
  !> 0 fits on every one, and the fit is then independent of their order.
  subroutine gpmodel_set_fit_rows(self, rows, ierr)
    class(GPModel), intent(inout) :: self
    integer, intent(in) :: rows
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_set_fit_rows(self%handle, int(rows, c_int))
    call report_status(rc, ierr)
  end subroutine

  !> Number of training observations the next hyperparameter fit uses at
  !> most, 0 for every one.
  function gpmodel_get_fit_rows(self, ierr) result(rows)
    class(GPModel), intent(in) :: self
    integer, intent(out), optional :: ierr
    integer :: rows
    integer(c_int) :: rc, out_rows

    out_rows = 0_c_int
    rc = c_gpr_model_get_fit_rows(self%handle, out_rows)
    rows = int(out_rows)
    call report_status(rc, ierr)
  end function

  !> Rgpot potential used as the residual prior mean. An empty spec clears it.
  subroutine gpmodel_set_prior_mean_potential(self, spec, ierr)
    class(GPModel), intent(inout) :: self
    character(len=*), intent(in) :: spec
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_set_prior_mean_potential(self%handle, to_c_string(spec))
    call report_status(rc, ierr)
  end subroutine

  !> GPR_MODEL_GP or GPR_MODEL_TP
  function gpmodel_model_type(self) result(model_type)
    class(GPModel), intent(in) :: self
    integer :: model_type
    model_type = int(c_gpr_model_type(self%handle))
  end function

  !> Number of kernel lengthscale parameters
  function gpmodel_n_lengthscales(self) result(n)
    class(GPModel), intent(in) :: self
    integer :: n
    n = int(c_gpr_model_n_lengthscales(self%handle))
  end function

  !> Get lengthscale values. out must hold n_lengthscales() values; a
  !> shorter array is refused with GPR_ERR_INVALID_ARG.
  subroutine gpmodel_get_lengthscales(self, out, ierr)
    class(GPModel), intent(in) :: self
    real(c_double), intent(out), contiguous :: out(:)
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    if (size(out) < c_gpr_model_n_lengthscales(self%handle)) then
      rc = GPR_ERR_INVALID_ARG
    else
      rc = c_gpr_model_get_lengthscales(self%handle, out)
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Set lengthscale values. values must hold n values.
  subroutine gpmodel_set_lengthscales(self, values, n, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: values(:)
    integer, intent(in) :: n
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    if (n < 0 .or. size(values) < n) then
      rc = GPR_ERR_INVALID_ARG
    else
      rc = c_gpr_model_set_lengthscales(self%handle, values, int(n, c_int))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Get signal variance
  subroutine gpmodel_get_magn_sigma2(self, val, ierr)
    class(GPModel), intent(in) :: self
    real(c_double), intent(out) :: val
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_get_magn_sigma2(self%handle, val)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Set signal variance
  subroutine gpmodel_set_magn_sigma2(self, val, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in) :: val
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_set_magn_sigma2(self%handle, val)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Get noise variance
  subroutine gpmodel_get_sigma2(self, val, ierr)
    class(GPModel), intent(in) :: self
    real(c_double), intent(out) :: val
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_get_sigma2(self%handle, val)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Configured numerical diagonal jitter variance.
  ! INTENT(INOUT) preserves the caller value when C rejects the handle.
  subroutine gpmodel_get_jitter(self, val, ierr)
    class(GPModel), intent(in) :: self
    real(c_double), intent(inout) :: val
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_get_jitter(self%handle, val)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Select the HS-SVD stable-basis backend for the next training call.
  subroutine gpmodel_set_hssvd_backend(self, enabled, ierr)
    class(GPModel), intent(inout) :: self
    logical, intent(in) :: enabled
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_set_hssvd_backend( &
        self%handle, merge(GPR_HSSVD_BACKEND_HSSVD, &
                           GPR_HSSVD_BACKEND_CHOLESKY, enabled))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Return whether the HS-SVD stable-basis backend is selected.
  subroutine gpmodel_get_hssvd_backend(self, enabled, ierr)
    class(GPModel), intent(in) :: self
    logical, intent(out) :: enabled
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc, value

    value = 0_c_int
    rc = c_gpr_model_get_hssvd_backend(self%handle, value)
    if (rc == GPR_SUCCESS) then
      enabled = value /= GPR_HSSVD_BACKEND_CHOLESKY
    else
      enabled = .false.
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Posterior mean weights. size(alpha) is the buffer capacity passed to C.
  ! A short or empty buffer returns GPR_ERR_INVALID_ARG and is not written.
  ! Capacity beyond the weight vector is left unchanged.
  subroutine gpmodel_get_alpha(self, alpha, ierr)
    class(GPModel), intent(in) :: self
    real(c_double), intent(inout), contiguous :: alpha(:)
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc
    integer(c_int) :: capacity
    real(c_double) :: unused(1)

    if (size(alpha, kind=c_size_t) > int(huge(0_c_int), c_size_t)) then
      rc = GPR_ERR_INVALID_ARG
    else if (size(alpha) == 0) then
      ! n <= 0 is rejected before C reads or writes the pointer.
      unused = 0.0_c_double
      rc = c_gpr_model_get_alpha(self%handle, unused, 0_c_int)
    else
      capacity = int(size(alpha), c_int)
      rc = c_gpr_model_get_alpha(self%handle, alpha, capacity)
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Set noise variance
  subroutine gpmodel_set_sigma2(self, val, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in) :: val
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_set_sigma2(self%handle, val)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Number of training observations
  function gpmodel_n_observations(self) result(n)
    class(GPModel), intent(in) :: self
    integer :: n
    n = int(c_gpr_model_n_observations(self%handle))
  end function

  !> TP prefactor (valid after training, TP models only)
  subroutine gpmodel_tp_prefactor(self, val, ierr)
    class(GPModel), intent(in) :: self
    real(c_double), intent(out) :: val
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_tp_prefactor(self%handle, val)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  function gpmodel_is_valid(self) result(valid)
    class(GPModel), intent(in) :: self
    logical :: valid
    valid = c_associated(self%handle)
  end function

  !> Assignment shares the handle; each wrapper releases its own reference.
  impure elemental subroutine gpmodel_assign(self, other)
    class(GPModel), intent(inout) :: self
    type(GPModel), intent(in) :: other
    type(c_ptr) :: handle
    integer, pointer :: references

    if (associated(self%references, other%references)) return
    handle = other%handle
    references => other%references
    if (associated(references)) references = references + 1
    call self%release()
    self%handle = handle
    self%references => references
  end subroutine

  subroutine gpmodel_release(self)
    class(GPModel), intent(inout) :: self
    if (associated(self%references)) then
      self%references = self%references - 1
      if (self%references == 0) then
        call c_gpr_model_destroy(self%handle)
        deallocate(self%references)
      end if
    end if
    self%handle = c_null_ptr
    nullify(self%references)
  end subroutine

  impure elemental subroutine gpmodel_finalize(self)
    type(GPModel), intent(inout) :: self
    call self%release()
  end subroutine

  ! ===================================================================
  ! NEBResult implementation
  ! ===================================================================

  function neb_converged(self) result(conv)
    class(NEBResult), intent(in) :: self
    logical :: conv
    conv = (c_gpr_neb_result_converged(self%handle) /= 0)
  end function

  function neb_oracle_calls(self) result(n)
    class(NEBResult), intent(in) :: self
    integer :: n
    n = int(c_gpr_neb_result_oracle_calls(self%handle))
  end function

  function neb_barrier(self) result(b)
    class(NEBResult), intent(in) :: self
    real(c_double) :: b
    b = c_gpr_neb_result_barrier(self%handle)
  end function

  function neb_n_images(self) result(n)
    class(NEBResult), intent(in) :: self
    integer :: n
    n = int(c_gpr_neb_result_n_images(self%handle))
  end function

  subroutine neb_image_energy(self, idx, energy, ierr)
    class(NEBResult), intent(in) :: self
    integer, intent(in) :: idx
    real(c_double), intent(out) :: energy
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_neb_result_image_energy(self%handle, int(idx, c_int), energy)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  subroutine neb_image_positions(self, idx, positions, n_coords, ierr)
    class(NEBResult), intent(in) :: self
    integer, intent(in) :: idx, n_coords
    real(c_double), intent(out), contiguous :: positions(:)
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    if (n_coords < 0 .or. size(positions) < n_coords) then
      rc = GPR_ERR_INVALID_ARG
    else
      rc = c_gpr_neb_result_image_positions(self%handle, int(idx, c_int), &
          positions, int(n_coords, c_int))
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> GPR_NEB_NOT_CONVERGED, GPR_NEB_FORCE_TOLERANCE or
  !> GPR_NEB_MODEL_NOISE_FLOOR.
  function neb_convergence_status(self) result(status)
    class(NEBResult), intent(in) :: self
    integer :: status
    status = int(c_gpr_neb_result_convergence_status(self%handle))
  end function

  function neb_outer_iterations(self) result(n)
    class(NEBResult), intent(in) :: self
    integer :: n
    n = int(c_gpr_neb_result_outer_iterations(self%handle))
  end function

  !> Energies of every image, endpoints included.
  subroutine neb_energies(self, energies, stat, errmsg)
    class(NEBResult), intent(in) :: self
    real(c_double), allocatable, intent(out) :: energies(:)
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    integer(c_int) :: n

    n = c_gpr_neb_result_n_images(self%handle)
    allocate(energies(max(n, 0)))
    if (n <= 0) then
      call report_status(GPR_ERR_NULL_HANDLE, stat, errmsg, &
          'NEBResult%energies: the result holds no path')
      return
    end if
    call report_status(c_gpr_neb_result_all_energies(self%handle, energies, &
        n), stat, errmsg)
  end subroutine

  !> 0-based index of the highest-energy image.
  function neb_max_energy_image(self) result(idx)
    class(NEBResult), intent(in) :: self
    integer :: idx
    idx = int(c_gpr_neb_result_max_energy_image(self%handle))
  end function

  !> Fill report (gpr_neb_report_t) from the result.
  subroutine neb_report(self, report, stat, errmsg)
    class(NEBResult), intent(in) :: self
    type(NEBReport), intent(inout) :: report
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg

    report%struct_size = c_sizeof(report)
    call report_status(c_gpr_neb_result_report(self%handle, report), stat, &
        errmsg)
  end subroutine

  function neb_is_valid(self) result(valid)
    class(NEBResult), intent(in) :: self
    logical :: valid
    valid = c_associated(self%handle)
  end function

  !> Assignment shares the handle; each wrapper releases its own reference.
  impure elemental subroutine neb_assign(self, other)
    class(NEBResult), intent(inout) :: self
    type(NEBResult), intent(in) :: other
    type(c_ptr) :: handle
    integer, pointer :: references

    if (associated(self%references, other%references)) return
    handle = other%handle
    references => other%references
    if (associated(references)) references = references + 1
    call self%release()
    self%handle = handle
    self%references => references
  end subroutine

  subroutine neb_release(self)
    class(NEBResult), intent(inout) :: self
    if (associated(self%references)) then
      self%references = self%references - 1
      if (self%references == 0) then
        call c_gpr_neb_result_destroy(self%handle)
        deallocate(self%references)
      end if
    end if
    self%handle = c_null_ptr
    nullify(self%references)
  end subroutine

  impure elemental subroutine neb_finalize(self)
    type(NEBResult), intent(inout) :: self
    call self%release()
  end subroutine

  ! ===================================================================
  ! Analytical potentials (convenience wrappers)
  ! ===================================================================

  !> Lennard-Jones energy and gradient
  subroutine gpr_lj_energy(x, n_atoms, epsilon, sigma, energy, gradient, ierr)
    real(c_double), intent(in), contiguous :: x(:)
    integer, intent(in) :: n_atoms
    real(c_double), intent(in) :: epsilon, sigma
    real(c_double), intent(out) :: energy
    real(c_double), intent(out), contiguous :: gradient(:)
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    if (n_atoms < 1 .or. size(x) < 3 * n_atoms .or. &
        size(gradient) < 3 * n_atoms) then
      rc = GPR_ERR_INVALID_ARG
    else
      rc = c_gpr_potential_lj(x, int(n_atoms, c_int), epsilon, sigma, &
          energy, gradient)
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Muller-Brown 2D potential
  subroutine gpr_muller_brown_energy(xy, energy, gradient, ierr)
    real(c_double), intent(in) :: xy(2)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out) :: gradient(2)
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_potential_muller_brown(xy, energy, gradient)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> LEPS collinear potential
  subroutine gpr_leps_energy(r, energy, gradient, ierr)
    real(c_double), intent(in) :: r(2)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out) :: gradient(2)
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_potential_leps(r, energy, gradient)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Oracle adapter for Lennard-Jones (user_data points to LJParams).
  subroutine gpr_oracle_lj(n_coords, positions, energy, gradient, user_data)
    integer, intent(in) :: n_coords
    real(c_double), intent(in) :: positions(:)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out) :: gradient(:)
    type(c_ptr), intent(in) :: user_data
    real(c_double) :: pos_pad(1), grad_pad(1)

    if (n_coords < 1 .or. size(positions) < n_coords .or. &
        size(gradient) < n_coords) then
      gradient = 0.0_c_double
      pos_pad = 0.0_c_double
      grad_pad = 0.0_c_double
      call c_gpr_oracle_lj(0_c_int, pos_pad, energy, grad_pad, user_data)
      return
    end if
    call c_gpr_oracle_lj(int(n_coords, c_int), positions, energy, gradient, &
        user_data)
  end subroutine

  !> Oracle adapter for Muller-Brown.
  subroutine gpr_oracle_muller_brown(n_coords, positions, energy, gradient, &
      user_data)
    integer, intent(in) :: n_coords
    real(c_double), intent(in) :: positions(:)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out) :: gradient(:)
    type(c_ptr), intent(in), optional :: user_data
    type(c_ptr) :: ud
    real(c_double) :: pos_pad(1), grad_pad(1)
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    if (n_coords < 1 .or. size(positions) < n_coords .or. &
        size(gradient) < n_coords) then
      gradient = 0.0_c_double
      pos_pad = 0.0_c_double
      grad_pad = 0.0_c_double
      call c_gpr_oracle_muller_brown(0_c_int, pos_pad, energy, grad_pad, ud)
      return
    end if
    call c_gpr_oracle_muller_brown(int(n_coords, c_int), positions, energy, &
        gradient, ud)
  end subroutine

  !> Oracle adapter for LEPS.
  subroutine gpr_oracle_leps(n_coords, positions, energy, gradient, user_data)
    integer, intent(in) :: n_coords
    real(c_double), intent(in) :: positions(:)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out) :: gradient(:)
    type(c_ptr), intent(in), optional :: user_data
    type(c_ptr) :: ud
    real(c_double) :: pos_pad(1), grad_pad(1)
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    if (n_coords < 1 .or. size(positions) < n_coords .or. &
        size(gradient) < n_coords) then
      gradient = 0.0_c_double
      pos_pad = 0.0_c_double
      grad_pad = 0.0_c_double
      call c_gpr_oracle_leps(0_c_int, pos_pad, energy, grad_pad, ud)
      return
    end if
    call c_gpr_oracle_leps(int(n_coords, c_int), positions, energy, &
        gradient, ud)
  end subroutine

  ! ===================================================================
  ! PotentialHandle implementation
  ! ===================================================================

  function gpr_potential_from_force(fn, user_data, stat, errmsg) result(self)
    procedure(gpr_force_interface) :: fn
    type(c_ptr), intent(in), optional :: user_data
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(PotentialHandle) :: self
    type(c_ptr) :: ud
    integer(c_int) :: rc

    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    self%handle = c_gpr_potential_from_force(c_funloc(fn), ud)
    if (c_associated(self%handle)) then
      allocate(self%references, source=1)
      rc = GPR_SUCCESS
    else
      rc = failed_status()
    end if
    call report_status(rc, stat, errmsg)
  end function

  !> A potential named in the registry. parameters is key=value text.
  !> An unknown name or an engine that fails to load returns an invalid
  !> handle and a status, and does not abort.
  function gpr_potential_from_name(name, parameters, stat, errmsg) result(self)
    character(len=*), intent(in) :: name
    character(len=*), intent(in), optional :: parameters
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(PotentialHandle) :: self
    character(len=:), allocatable, target :: c_name, c_parameters
    integer(c_int) :: rc

    c_name = to_c_string(name)
    if (present(parameters)) then
      c_parameters = to_c_string(parameters)
      self%handle = c_gpr_potential_from_name(c_loc(c_name), c_loc(c_parameters))
    else
      self%handle = c_gpr_potential_from_name(c_loc(c_name), c_null_ptr)
    end if
    if (c_associated(self%handle)) then
      allocate(self%references, source=1)
      rc = GPR_SUCCESS
    else
      rc = failed_status()
    end if
    call report_status(rc, stat, errmsg)
  end function

  function gpr_potential_from_force_with_uncertainty(fn, user_data, stat, &
      errmsg) result(self)
    procedure(gpr_force_with_uncertainty_interface) :: fn
    type(c_ptr), intent(in), optional :: user_data
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(PotentialHandle) :: self
    type(c_ptr) :: ud
    integer(c_int) :: rc

    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    self%handle = c_gpr_potential_from_force_with_uncertainty(c_funloc(fn), ud)
    if (c_associated(self%handle)) then
      allocate(self%references, source=1)
      rc = GPR_SUCCESS
    else
      rc = failed_status()
    end if
    call report_status(rc, stat, errmsg)
  end function

  subroutine pot_force(self, n_atoms, R, atomic_nrs, F, energy, &
      energy_noise_rms, box, stat, errmsg)
    class(PotentialHandle), intent(in) :: self
    integer, intent(in) :: n_atoms
    real(c_double), intent(in) :: R(:)
    integer, intent(in) :: atomic_nrs(:)
    real(c_double), intent(out) :: F(:)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out), optional, target :: energy_noise_rms
    real(c_double), intent(in), optional, target :: box(9)
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    integer(c_int), allocatable :: z(:)
    type(c_ptr) :: p_en, p_box
    real(c_double), target :: zero_box(9)
    integer(c_int) :: rc

    if (n_atoms <= 0 .or. n_atoms > huge(n_atoms) / 3 .or. &
        size(atomic_nrs) < n_atoms) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'PotentialHandle%force: array sizes do not match n_atoms')
      return
    end if
    if (size(R) < 3 * n_atoms .or. size(F) < 3 * n_atoms) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'PotentialHandle%force: array sizes do not match n_atoms')
      return
    end if
    z = int(atomic_nrs(1:n_atoms), c_int)
    p_en = c_null_ptr
    if (present(energy_noise_rms)) p_en = c_loc(energy_noise_rms)
    zero_box = 0.0d0
    if (present(box)) then
      p_box = c_loc(box)
    else
      p_box = c_loc(zero_box)
    end if
    rc = c_gpr_potential_force(self%handle, int(n_atoms, c_long), R, z, F, &
        energy, p_en, p_box)
    call report_status(rc, stat, errmsg)
  end subroutine

  subroutine pot_force_with_uncertainty(self, n_atoms, R, atomic_nrs, F, &
      energy, energy_noise_rms, force_noise_rms, box, stat, errmsg)
    class(PotentialHandle), intent(in) :: self
    integer, intent(in) :: n_atoms
    real(c_double), intent(in) :: R(:)
    integer, intent(in) :: atomic_nrs(:)
    real(c_double), intent(out) :: F(:)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out), optional, target :: energy_noise_rms
    real(c_double), intent(out), optional, target :: force_noise_rms
    real(c_double), intent(in), optional, target :: box(9)
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    integer(c_int), allocatable :: z(:)
    type(c_ptr) :: p_en, p_fn, p_box
    real(c_double), target :: zero_box(9)
    integer(c_int) :: rc

    if (n_atoms <= 0 .or. n_atoms > huge(n_atoms) / 3 .or. &
        size(atomic_nrs) < n_atoms) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'PotentialHandle%force_with_uncertainty: array sizes do not match')
      return
    end if
    if (size(R) < 3 * n_atoms .or. size(F) < 3 * n_atoms) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'PotentialHandle%force_with_uncertainty: array sizes do not match')
      return
    end if
    z = int(atomic_nrs(1:n_atoms), c_int)
    p_en = c_null_ptr
    if (present(energy_noise_rms)) p_en = c_loc(energy_noise_rms)
    p_fn = c_null_ptr
    if (present(force_noise_rms)) p_fn = c_loc(force_noise_rms)
    zero_box = 0.0d0
    if (present(box)) then
      p_box = c_loc(box)
    else
      p_box = c_loc(zero_box)
    end if
    rc = c_gpr_potential_force_with_uncertainty(self%handle, &
        int(n_atoms, c_long), R, z, F, energy, p_en, p_fn, p_box)
    call report_status(rc, stat, errmsg)
  end subroutine

  function pot_is_valid(self) result(valid)
    class(PotentialHandle), intent(in) :: self
    logical :: valid
    valid = c_associated(self%handle)
  end function

  function pot_get_handle(self) result(h)
    class(PotentialHandle), intent(in) :: self
    type(c_ptr) :: h
    h = self%handle
  end function

  impure elemental subroutine pot_assign(self, other)
    class(PotentialHandle), intent(inout) :: self
    type(PotentialHandle), intent(in) :: other
    type(c_ptr) :: handle
    integer, pointer :: references

    if (associated(self%references, other%references)) return
    handle = other%handle
    references => other%references
    if (associated(references)) references = references + 1
    call self%release()
    self%handle = handle
    self%references => references
  end subroutine

  subroutine pot_release(self)
    class(PotentialHandle), intent(inout) :: self
    if (associated(self%references)) then
      self%references = self%references - 1
      if (self%references == 0) then
        call c_gpr_potential_destroy(self%handle)
        deallocate(self%references)
      end if
    end if
    self%handle = c_null_ptr
    nullify(self%references)
  end subroutine

  impure elemental subroutine pot_finalize(self)
    type(PotentialHandle), intent(inout) :: self
    call self%release()
  end subroutine

  ! ===================================================================
  ! Strings and status
  ! ===================================================================

  !> Copy of a NUL-terminated C string; empty for C_NULL_PTR.
  function from_c_string(p) result(s)
    type(c_ptr), intent(in) :: p
    character(len=:), allocatable :: s
    character(kind=c_char), pointer :: chars(:)
    integer :: n, i

    if (.not. c_associated(p)) then
      s = ''
      return
    end if
    n = int(c_strlen(p))
    call c_f_pointer(p, chars, [n])
    allocate(character(len=n) :: s)
    do i = 1, n
      s(i:i) = chars(i)
    end do
  end function

  !> Fortran string as a C string (trailing blanks dropped).
  pure function to_c_string(s) result(c)
    character(len=*), intent(in) :: s
    character(kind=c_char, len=len_trim(s) + 1) :: c
    c = trim(s) // c_null_char
  end function

  !> Return rc the way the intrinsic statements do: with stat present it
  !> receives the status and errmsg, if present, the message of a failure;
  !> without stat a failure stops the program with that message.
  subroutine report_status(rc, stat, errmsg, message)
    integer(c_int), intent(in) :: rc
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    character(len=*), intent(in), optional :: message
    character(len=:), allocatable :: text

    if (present(stat)) stat = int(rc)
    if (rc == GPR_SUCCESS) return
    if (present(message)) then
      text = message
    else
      text = gpr_error_message()
    end if
    if (present(errmsg)) errmsg = text
    if (.not. present(stat)) error stop text
  end subroutine

  !> gpr_atoms_config_defaults() of the loaded library.
  function gpr_atoms_config_defaults() result(config)
    type(AtomsDescriptor) :: config
    config = c_gpr_atoms_config_defaults()
  end function

  !> gpr_atoms_simple() of the loaded library.
  function gpr_atoms_simple(n_atoms) result(config)
    integer, intent(in) :: n_atoms
    type(AtomsDescriptor) :: config
    config = c_gpr_atoms_simple(int(n_atoms, c_int))
  end function

  !> gpr_dimer_config_defaults() of the loaded library; equal to a
  !> default-initialized DimerConfig.
  function gpr_dimer_config_defaults() result(config)
    type(DimerConfig) :: config
    config = c_gpr_dimer_config_defaults()
  end function

  !> gpr_training_config_defaults() of the loaded library: no bound and
  !> no row callback (ABI 1.28).
  function gpr_training_config_defaults() result(config)
    type(TrainingConfig) :: config
    config = c_gpr_training_config_defaults()
  end function

  !> gpr_model_config_defaults() of the loaded library.
  function gpr_model_config_defaults() result(config)
    type(ModelConfig) :: config
    config = c_gpr_model_config_defaults()
  end function

  !> gpr_neb_config_defaults() of the loaded library.
  function gpr_neb_config_defaults() result(config)
    type(NEBConfig) :: config
    config = c_gpr_neb_config_defaults()
  end function

  !> gpr_minimize_config_defaults() of the loaded library.
  function gpr_minimize_config_defaults() result(config)
    type(MinimizeConfig) :: config
    config = c_gpr_minimize_config_defaults()
  end function

  !> gpr_ocineb_config_defaults() of the loaded library.
  function gpr_ocineb_config_defaults() result(config)
    type(OCINEBConfig) :: config
    config = c_gpr_ocineb_config_defaults()
  end function

  !> Version components of the loaded library.
  subroutine gpr_version_components(major, minor, patch)
    integer, intent(out) :: major, minor, patch
    integer(c_int) :: a, b, c
    call c_gpr_version_components(a, b, c)
    major = int(a)
    minor = int(b)
    patch = int(c)
  end subroutine

  !> ABI version of the loaded library (GPR_C_ABI_MAJOR/MINOR give this
  !> module's).
  subroutine gpr_abi_version(major, minor)
    integer, intent(out) :: major, minor
    integer(c_int) :: a, b
    call c_gpr_abi_version(a, b)
    major = int(a)
    minor = int(b)
  end subroutine

  !> Name of a status code, e.g. "GPR_ERR_ORACLE".
  function gpr_status_name(status) result(name)
    integer, intent(in) :: status
    character(len=:), allocatable :: name
    name = from_c_string(c_gpr_status_name(int(status, c_int)))
  end function

  !> Status of the last failing call on this thread; GPR_SUCCESS after a
  !> call that succeeded.
  function gpr_last_status() result(status)
    integer :: status
    status = int(c_gpr_last_status())
  end function

  !> Status of a constructor that returned no handle.
  function failed_status() result(rc)
    integer(c_int) :: rc
    rc = c_gpr_last_status()
    if (rc == GPR_SUCCESS) rc = GPR_ERR_INTERNAL
  end function

  !> "slate", "scalapack", "kokkos", "cusolver", "cholmod", "stdpar" or
  !> "eigen".
  function gpr_backend_name() result(name)
    character(len=:), allocatable :: name
    name = from_c_string(c_gpr_backend_name())
  end function

  !> True when the linear-algebra backend needs MPI initialized first.
  function gpr_backend_requires_mpi() result(requires)
    logical :: requires
    requires = c_gpr_backend_requires_mpi() /= 0
  end function

  function gpr_mpi_initialized() result(initialized)
    logical :: initialized
    initialized = c_gpr_mpi_initialized() /= 0
  end function

  !> Rank in MPI_COMM_WORLD, 0 without MPI.
  function gpr_mpi_world_rank() result(rank)
    integer :: rank
    rank = int(c_gpr_mpi_world_rank())
  end function

  !> Size of MPI_COMM_WORLD, 1 without MPI.
  function gpr_mpi_world_size() result(size_)
    integer :: size_
    size_ = int(c_gpr_mpi_world_size())
  end function

  !> OpenMP thread budget, 1 without OpenMP.
  function gpr_omp_max_threads() result(threads)
    integer :: threads
    threads = int(c_gpr_omp_max_threads())
  end function

  !> Library version string, "major.minor.patch".
  function gpr_version_string() result(version)
    character(len=:), allocatable :: version
    version = from_c_string(c_gpr_version())
  end function

  !> Library version, the commit when the build recorded one, and the
  !> versions of the linked libraries. The caller does not free the string.
  function gpr_build_report() result(report)
    character(len=:), allocatable :: report
    report = from_c_string(c_gpr_build_report())
  end function

  !> rgmin method of the next RGMIN_OPT search on this thread.
  subroutine gpr_neb_request_rgmin_method(name, stat, errmsg)
    character(len=*), intent(in) :: name
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    character(len=:), allocatable, target :: text
    integer(c_int) :: rc
    text = to_c_string(name)
    rc = c_gpr_neb_request_rgmin_method(c_loc(text))
    call report_status(rc, stat, errmsg)
  end subroutine

  !> gp-state archive of the next NEB search on this thread. An empty
  !> path clears a pending request.
  subroutine gpr_neb_request_restart(path, stat, errmsg)
    character(len=*), intent(in) :: path
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    character(len=:), allocatable, target :: text
    integer(c_int) :: rc
    text = to_c_string(path)
    rc = c_gpr_neb_request_restart(c_loc(text))
    call report_status(rc, stat, errmsg)
  end subroutine

  !> Requested thread count of the kernel tiles.
  subroutine gpr_set_tile_threads(threads, stat, errmsg)
    integer, intent(in) :: threads
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    call report_status(c_gpr_set_tile_threads(int(threads, c_int)), stat, &
        errmsg)
  end subroutine

  function gpr_tile_threads() result(threads)
    integer :: threads
    threads = int(c_gpr_tile_threads())
  end function

  !> Message of the last failing call on this thread.
  function gpr_error_message() result(message)
    character(len=:), allocatable :: message
    message = gpr_last_error_message()
  end function

  !> Same string as gpr_error_message. This is the C name.
  function gpr_last_error_message() result(message)
    character(len=:), allocatable :: message
    message = from_c_string(c_gpr_last_error())
  end function

  !> Alias of gpr_last_error_message matching gpr_last_error in gpridge_c.h.
  function gpr_last_error() result(message)
    character(len=:), allocatable :: message
    message = from_c_string(c_gpr_last_error_raw())
  end function

  !> Check that the loaded library implements the ABI this module binds.
  subroutine gpr_check_abi(stat, errmsg)
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    call report_status(c_gpr_abi_check(GPR_C_ABI_MAJOR, GPR_C_ABI_MINOR), &
        stat, errmsg)
  end subroutine

  ! ===================================================================
  ! Runtime configuration
  ! ===================================================================

  !> Set the number of tile and panel workers per rank.
  subroutine gpr_set_linalg_threads(threads, stat, errmsg)
    integer, intent(in) :: threads
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    call report_status(c_gpr_set_linalg_threads(int(threads, c_int)), &
        stat, errmsg)
  end subroutine

  !> Zero the train-phase wall-time accumulators.
  subroutine gpr_train_phase_reset()
    call c_gpr_train_phase_reset()
  end subroutine

  !> Read the five train-phase wall-time accumulators.
  subroutine gpr_train_phase_read(factor_s, solve_s, eigen_s, kernel_s, &
      hessian_s)
    real(c_double), intent(out), optional, target :: factor_s, solve_s, &
        eigen_s, kernel_s, hessian_s
    type(c_ptr) :: p_fac, p_sol, p_eig, p_ker, p_hes

    p_fac = c_null_ptr
    p_sol = c_null_ptr
    p_eig = c_null_ptr
    p_ker = c_null_ptr
    p_hes = c_null_ptr
    if (present(factor_s)) p_fac = c_loc(factor_s)
    if (present(solve_s)) p_sol = c_loc(solve_s)
    if (present(eigen_s)) p_eig = c_loc(eigen_s)
    if (present(kernel_s)) p_ker = c_loc(kernel_s)
    if (present(hessian_s)) p_hes = c_loc(hessian_s)
    call c_gpr_train_phase_read(p_fac, p_sol, p_eig, p_ker, p_hes)
  end subroutine

  !> Read the train-phase leaf accumulators (setup, conditioning, etc.).
  subroutine gpr_train_phase_read_leaves(setup_s, descriptor_s, posterior_s, &
      subset_s, objective_s, condition_s, cache_s, curvature_s, energy_s, &
      schedule_s)
    real(c_double), intent(out), optional, target :: setup_s, descriptor_s, &
        posterior_s, subset_s, objective_s, condition_s, cache_s, curvature_s, &
        energy_s, schedule_s
    type(c_ptr) :: p1, p2, p3, p4, p5, p6, p7, p8, p9, p10

    p1 = c_null_ptr; p2 = c_null_ptr; p3 = c_null_ptr; p4 = c_null_ptr
    p5 = c_null_ptr; p6 = c_null_ptr; p7 = c_null_ptr; p8 = c_null_ptr
    p9 = c_null_ptr; p10 = c_null_ptr
    if (present(setup_s)) p1 = c_loc(setup_s)
    if (present(descriptor_s)) p2 = c_loc(descriptor_s)
    if (present(posterior_s)) p3 = c_loc(posterior_s)
    if (present(subset_s)) p4 = c_loc(subset_s)
    if (present(objective_s)) p5 = c_loc(objective_s)
    if (present(condition_s)) p6 = c_loc(condition_s)
    if (present(cache_s)) p7 = c_loc(cache_s)
    if (present(curvature_s)) p8 = c_loc(curvature_s)
    if (present(energy_s)) p9 = c_loc(energy_s)
    if (present(schedule_s)) p10 = c_loc(schedule_s)
    call c_gpr_train_phase_read_leaves(p1, p2, p3, p4, p5, p6, p7, p8, p9, p10)
  end subroutine

  !> "" for the native product, "scheme2:fp64[...]" / "scheme2:int8[...]"
  !> for a Scheme II engine, or the path of a product library.
  subroutine gpr_set_training_product(spec, stat, errmsg)
    character(len=*), intent(in) :: spec
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    call report_status(c_gpr_set_training_product(to_c_string(spec)), &
        stat, errmsg)
  end subroutine

  !> Thread-local rgpot potential used as the residual prior mean.
  !> An empty spec clears the choice.
  subroutine gpr_set_prior_mean_potential(spec, stat, errmsg)
    character(len=*), intent(in) :: spec
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    call report_status(c_gpr_set_prior_mean_potential(to_c_string(spec)), &
        stat, errmsg)
  end subroutine

  function gpr_training_product_configured() result(configured)
    logical :: configured
    configured = c_gpr_training_product_configured() /= 0
  end function

  !> Check that an AOTInductor model package runs on this CPU.
  subroutine gpr_check_model_package(path, stat, errmsg)
    character(len=*), intent(in) :: path
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    call report_status(c_gpr_check_model_package(to_c_string(path)), &
        stat, errmsg)
  end subroutine

  ! ===================================================================
  ! Searches
  ! ===================================================================

  !> NEB between R_initial and R_final with n_images intermediate images.
  !> config%mode selects standard, AIE or OIE without a surrogate. A GP
  !> mode runs when the coordinate length is three times an atom count,
  !> with every atom moving and the library GP settings. Any other length
  !> is refused; use gpr_neb_search_gp to pass atoms and a model. On
  !> success result holds the path.
  subroutine gpr_neb_search(oracle, R_initial, R_final, n_images, config, &
      result, stat, errmsg, user_data)
    procedure(gpr_oracle_interface) :: oracle
    real(c_double), intent(in) :: R_initial(:), R_final(:)
    integer, intent(in) :: n_images
    type(NEBConfig), intent(in) :: config
    type(NEBResult), intent(inout) :: result
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(c_ptr), intent(in), optional :: user_data
    type(c_ptr) :: ud, handle

    call result%release()
    if (size(R_final) /= size(R_initial)) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'gpr_neb_search: R_initial and R_final differ in size')
      return
    end if
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    handle = c_gpr_neb_search(c_funloc(oracle), ud, R_initial, R_final, &
        int(size(R_initial), c_int), int(n_images, c_int), config)
    call adopt_neb_result(handle, result, stat, errmsg)
  end subroutine

  !> Local band (gpr_neb_search_local). config and local default to the
  !> library defaults. atoms, when present, is the full system and frozen
  !> atoms stay at R_initial; without it every coordinate moves. box is
  !> absent for an isolated system. A failure leaves the reason in
  !> gpr_last_error_message().
  subroutine gpr_neb_search_local(oracle, R_initial, R_final, n_images, &
      result, stat, errmsg, config, local, atoms, box, user_data)
    procedure(gpr_oracle_interface) :: oracle
    real(c_double), intent(in) :: R_initial(:), R_final(:)
    integer, intent(in) :: n_images
    type(NEBResult), intent(inout) :: result
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(NEBConfig), intent(in), optional, target :: config
    type(LocalBandConfig), intent(in), optional, target :: local
    type(AtomsConfig), intent(in), optional :: atoms
    real(c_double), intent(in), optional, target :: box(9)
    type(c_ptr), intent(in), optional :: user_data
    type(c_ptr) :: ud, handle, patoms, pbox, pconfig, plocal

    call result%release()
    if (size(R_final) /= size(R_initial)) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'gpr_neb_search_local: R_initial and R_final differ in size')
      return
    end if
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    patoms = c_null_ptr
    if (present(atoms)) patoms = atoms%get_handle()
    pbox = c_null_ptr
    if (present(box)) pbox = c_loc(box)
    pconfig = c_null_ptr
    if (present(config)) pconfig = c_loc(config)
    plocal = c_null_ptr
    if (present(local)) plocal = c_loc(local)
    handle = c_gpr_neb_search_local(c_funloc(oracle), ud, patoms, pbox, &
        R_initial, R_final, int(size(R_initial), c_int), &
        int(n_images, c_int), pconfig, plocal)
    call adopt_neb_result(handle, result, stat, errmsg)
  end subroutine

  !> gpr_neb_search_local over a force callback. atomic_nrs names the
  !> atoms when atoms is absent.
  subroutine gpr_neb_search_local_potential(force, atomic_nrs, R_initial, &
      R_final, n_images, result, stat, errmsg, config, local, atoms, box, &
      user_data)
    procedure(gpr_force_interface) :: force
    integer, intent(in) :: atomic_nrs(:)
    real(c_double), intent(in) :: R_initial(:), R_final(:)
    integer, intent(in) :: n_images
    type(NEBResult), intent(inout) :: result
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(NEBConfig), intent(in), optional, target :: config
    type(LocalBandConfig), intent(in), optional, target :: local
    type(AtomsConfig), intent(in), optional :: atoms
    real(c_double), intent(in), optional, target :: box(9)
    type(c_ptr), intent(in), optional :: user_data
    type(c_ptr) :: ud, pot, handle, patoms, pbox, pconfig, plocal, pz
    integer(c_int), allocatable, target :: z(:)

    call result%release()
    if (size(R_final) /= size(R_initial)) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'gpr_neb_search_local_potential: R_initial and R_final differ ' // &
          'in size')
      return
    end if
    if (.not. present(atoms) .or. size(atomic_nrs) > 0) then
      if (modulo(size(R_initial), 3) /= 0 .or. &
          size(atomic_nrs) /= size(R_initial) / 3) then
        call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
            'gpr_neb_search_local_potential: atomic_nrs must name every atom')
        return
      end if
    end if
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    pot = c_gpr_potential_from_force(c_funloc(force), ud)
    if (.not. c_associated(pot)) then
      call report_status(failed_status(), stat, errmsg)
      return
    end if
    allocate(z(size(atomic_nrs)))
    z = int(atomic_nrs, c_int)
    pz = c_null_ptr
    if (size(z) > 0) pz = c_loc(z)
    patoms = c_null_ptr
    if (present(atoms)) patoms = atoms%get_handle()
    pbox = c_null_ptr
    if (present(box)) pbox = c_loc(box)
    pconfig = c_null_ptr
    if (present(config)) pconfig = c_loc(config)
    plocal = c_null_ptr
    if (present(local)) plocal = c_loc(local)
    handle = c_gpr_neb_search_local_potential(pot, pz, pbox, patoms, &
        R_initial, R_final, int(size(R_initial), c_int), &
        int(n_images, c_int), pconfig, plocal)
    call c_gpr_potential_destroy(pot)
    call adopt_neb_result(handle, result, stat, errmsg)
  end subroutine

  !> Ask the next band search on this thread for the index certificate.
  !> step 0 keeps the library stencil step. On the periodic band searches a
  !> nonzero step takes precedence over LocalBandConfig%certificate_step.
  subroutine gpr_neb_request_index_certificate(enable, step, stat, errmsg)
    logical, intent(in) :: enable
    real(c_double), intent(in) :: step
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    integer(c_int) :: flag
    flag = 0
    if (enable) flag = 1
    call report_status(c_gpr_neb_request_index_certificate(flag, step), &
        stat, errmsg)
  end subroutine

  !> Select SIDPP (true) or classic IDPP (false) for the next NEB search
  !> on this thread. SIDPP is the library default. The periodic band
  !> searches take PeriodicBandConfig%initial alone, so the request has no
  !> effect on them; they still consume it.
  subroutine gpr_neb_request_sidpp(enable, stat, errmsg)
    logical, intent(in) :: enable
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    integer(c_int) :: flag
    flag = 0
    if (enable) flag = 1
    call report_status(c_gpr_neb_request_sidpp(flag), stat, errmsg)
  end subroutine

  !> Stencil of the next non-local NEB search on this thread.
  !> mode 0 measures every coordinate; mode 1 measures the vibrational
  !> directions. A local or periodic band takes LocalBandConfig instead.
  subroutine gpr_neb_request_vibrational_stencil(mode, stat, errmsg)
    integer, intent(in) :: mode
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    call report_status(c_gpr_neb_request_vibrational_stencil(int(mode, c_int)), &
        stat, errmsg)
  end subroutine

  function gpr_local_band_config_defaults() result(config)
    type(LocalBandConfig) :: config
    config = c_gpr_local_band_config_defaults()
  end function

  function gpr_periodic_band_config_defaults() result(config)
    type(PeriodicBandConfig) :: config
    config = c_gpr_periodic_band_config_defaults()
  end function

  !> Periodic local band (gpr_neb_search_periodic), the binding of
  !> GPLocalBand. periodic and local default to the library defaults.
  !> atoms and box are as for gpr_neb_search_local. The search does not
  !> certify; gpr_neb_request_index_certificate, called first, does.
  subroutine gpr_neb_search_periodic(oracle, R_initial, R_final, n_images, &
      result, stat, errmsg, periodic, local, atoms, box, user_data)
    procedure(gpr_oracle_interface) :: oracle
    real(c_double), intent(in) :: R_initial(:), R_final(:)
    integer, intent(in) :: n_images
    type(NEBResult), intent(inout) :: result
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(PeriodicBandConfig), intent(in), optional, target :: periodic
    type(LocalBandConfig), intent(in), optional, target :: local
    type(AtomsConfig), intent(in), optional :: atoms
    real(c_double), intent(in), optional, target :: box(9)
    type(c_ptr), intent(in), optional :: user_data
    type(c_ptr) :: ud, handle, patoms, pbox, pperiodic, plocal

    call result%release()
    if (size(R_final) /= size(R_initial)) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'gpr_neb_search_periodic: R_initial and R_final differ in size')
      return
    end if
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    patoms = c_null_ptr
    if (present(atoms)) patoms = atoms%get_handle()
    pbox = c_null_ptr
    if (present(box)) pbox = c_loc(box)
    pperiodic = c_null_ptr
    if (present(periodic)) pperiodic = c_loc(periodic)
    plocal = c_null_ptr
    if (present(local)) plocal = c_loc(local)
    handle = c_gpr_neb_search_periodic(c_funloc(oracle), ud, patoms, pbox, &
        R_initial, R_final, int(size(R_initial), c_int), &
        int(n_images, c_int), pperiodic, plocal)
    call adopt_neb_result(handle, result, stat, errmsg)
  end subroutine

  !> gpr_neb_search_periodic over a force callback.
  subroutine gpr_neb_search_periodic_potential(force, atomic_nrs, R_initial, &
      R_final, n_images, result, stat, errmsg, periodic, local, atoms, box, &
      user_data)
    procedure(gpr_force_interface) :: force
    integer, intent(in) :: atomic_nrs(:)
    real(c_double), intent(in) :: R_initial(:), R_final(:)
    integer, intent(in) :: n_images
    type(NEBResult), intent(inout) :: result
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(PeriodicBandConfig), intent(in), optional, target :: periodic
    type(LocalBandConfig), intent(in), optional, target :: local
    type(AtomsConfig), intent(in), optional :: atoms
    real(c_double), intent(in), optional, target :: box(9)
    type(c_ptr), intent(in), optional :: user_data
    type(c_ptr) :: ud, pot, handle, patoms, pbox, pperiodic, plocal, pz
    integer(c_int), allocatable, target :: z(:)

    call result%release()
    if (size(R_final) /= size(R_initial)) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'gpr_neb_search_periodic_potential: R_initial and R_final differ ' // &
          'in size')
      return
    end if
    if (.not. present(atoms) .or. size(atomic_nrs) > 0) then
      if (modulo(size(R_initial), 3) /= 0 .or. &
          size(atomic_nrs) /= size(R_initial) / 3) then
        call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
            'gpr_neb_search_periodic_potential: atomic_nrs must name every atom')
        return
      end if
    end if
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    pot = c_gpr_potential_from_force(c_funloc(force), ud)
    if (.not. c_associated(pot)) then
      call report_status(failed_status(), stat, errmsg)
      return
    end if
    allocate(z(size(atomic_nrs)))
    z = int(atomic_nrs, c_int)
    pz = c_null_ptr
    if (size(z) > 0) pz = c_loc(z)
    patoms = c_null_ptr
    if (present(atoms)) patoms = atoms%get_handle()
    pbox = c_null_ptr
    if (present(box)) pbox = c_loc(box)
    pperiodic = c_null_ptr
    if (present(periodic)) pperiodic = c_loc(periodic)
    plocal = c_null_ptr
    if (present(local)) plocal = c_loc(local)
    handle = c_gpr_neb_search_periodic_potential(pot, pz, pbox, patoms, &
        R_initial, R_final, int(size(R_initial), c_int), &
        int(n_images, c_int), pperiodic, plocal)
    call c_gpr_potential_destroy(pot)
    call adopt_neb_result(handle, result, stat, errmsg)
  end subroutine

  !> Take ownership of a NEB result handle; a null handle reports the
  !> status of the failed call.
  subroutine adopt_neb_result(handle, result, stat, errmsg)
    type(c_ptr), intent(in) :: handle
    type(NEBResult), intent(inout) :: result
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    integer(c_int) :: rc

    if (c_associated(handle)) then
      result%handle = handle
      allocate(result%references, source=1)
      rc = GPR_SUCCESS
    else
      rc = failed_status()
    end if
    call report_status(rc, stat, errmsg)
  end subroutine

  !> NEB without a GP over a force callback of n_atoms = size(atomic_nrs)
  !> atoms (R_initial and R_final have 3*n_atoms values). box (3x3,
  !> row-major) defaults to zeros, an isolated system.
  subroutine gpr_neb_search_potential(force, atomic_nrs, R_initial, R_final, &
      n_images, config, result, stat, errmsg, box, user_data)
    procedure(gpr_force_interface) :: force
    integer, intent(in) :: atomic_nrs(:)
    real(c_double), intent(in) :: R_initial(:), R_final(:)
    integer, intent(in) :: n_images
    type(NEBConfig), intent(in) :: config
    type(NEBResult), intent(inout) :: result
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    real(c_double), intent(in), optional :: box(9)
    type(c_ptr), intent(in), optional :: user_data
    real(c_double) :: cell(9)
    type(c_ptr) :: ud, pot, handle

    call result%release()
    if (size(R_final) /= size(R_initial) .or. &
        size(R_initial) /= 3 * size(atomic_nrs)) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'gpr_neb_search_potential: R_initial, R_final and atomic_nrs ' // &
          'differ in size')
      return
    end if
    cell = 0.0d0
    if (present(box)) cell = box
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    pot = c_gpr_potential_from_force(c_funloc(force), ud)
    if (.not. c_associated(pot)) then
      call report_status(failed_status(), stat, errmsg)
      return
    end if
    handle = c_gpr_neb_search_potential(pot, int(atomic_nrs, c_int), cell, &
        R_initial, R_final, int(size(R_initial), c_int), &
        int(n_images, c_int), config)
    call c_gpr_potential_destroy(pot)
    call adopt_neb_result(handle, result, stat, errmsg)
  end subroutine

  !> GP-accelerated NEB (gpr_neb_search_gp): R_initial and R_final hold
  !> every atom of atoms (3*n_atoms values); frozen atoms stay put and the
  !> oracle sees full-length arrays. config%mode must be GPR_NEB_GP_OIE or
  !> GPR_NEB_GP_AIE. model defaults to the gprn NEB GP settings.
  subroutine gpr_neb_search_gp(oracle, atoms, R_initial, R_final, n_images, &
      config, result, stat, errmsg, model, user_data)
    procedure(gpr_oracle_interface) :: oracle
    type(AtomsConfig), intent(in) :: atoms
    real(c_double), intent(in) :: R_initial(:), R_final(:)
    integer, intent(in) :: n_images
    type(NEBConfig), intent(in) :: config
    type(NEBResult), intent(inout) :: result
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(ModelConfig), intent(in), optional, target :: model
    type(c_ptr), intent(in), optional :: user_data
    type(c_ptr) :: ud, pmodel, handle

    call result%release()
    if (size(R_final) /= size(R_initial)) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'gpr_neb_search_gp: R_initial and R_final differ in size')
      return
    end if
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    pmodel = c_null_ptr
    if (present(model)) pmodel = c_loc(model)
    handle = c_gpr_neb_search_gp(c_funloc(oracle), ud, atoms%get_handle(), &
        pmodel, R_initial, R_final, int(size(R_initial), c_int), &
        int(n_images, c_int), config)
    call adopt_neb_result(handle, result, stat, errmsg)
  end subroutine

  !> gpr_neb_search_gp over a force callback. The callback receives the
  !> atomic numbers of atoms; box (3x3, row-major) is absent for an
  !> isolated system.
  subroutine gpr_neb_search_gp_potential(force, atoms, R_initial, R_final, &
      n_images, config, result, stat, errmsg, model, box, user_data)
    procedure(gpr_force_interface) :: force
    type(AtomsConfig), intent(in) :: atoms
    real(c_double), intent(in) :: R_initial(:), R_final(:)
    integer, intent(in) :: n_images
    type(NEBConfig), intent(in) :: config
    type(NEBResult), intent(inout) :: result
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(ModelConfig), intent(in), optional, target :: model
    real(c_double), intent(in), optional, target :: box(9)
    type(c_ptr), intent(in), optional :: user_data
    type(c_ptr) :: ud, pmodel, pbox, pot, handle

    call result%release()
    if (size(R_final) /= size(R_initial)) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'gpr_neb_search_gp_potential: R_initial and R_final differ in size')
      return
    end if
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    pmodel = c_null_ptr
    if (present(model)) pmodel = c_loc(model)
    pbox = c_null_ptr
    if (present(box)) pbox = c_loc(box)
    pot = c_gpr_potential_from_force(c_funloc(force), ud)
    if (.not. c_associated(pot)) then
      call report_status(failed_status(), stat, errmsg)
      return
    end if
    handle = c_gpr_neb_search_gp_potential(pot, atoms%get_handle(), pbox, &
        pmodel, R_initial, R_final, int(size(R_initial), c_int), &
        int(n_images, c_int), config)
    call c_gpr_potential_destroy(pot)
    call adopt_neb_result(handle, result, stat, errmsg)
  end subroutine

  !> GP-NEB with dimer bursts on the climbing image (gpr_ocineb_search).
  !> Arguments as gpr_neb_search_gp; oci defaults to OCINEBConfig().
  subroutine gpr_ocineb_search(oracle, atoms, R_initial, R_final, n_images, &
      config, result, stat, errmsg, oci, model, user_data)
    procedure(gpr_oracle_interface) :: oracle
    type(AtomsConfig), intent(in) :: atoms
    real(c_double), intent(in) :: R_initial(:), R_final(:)
    integer, intent(in) :: n_images
    type(NEBConfig), intent(in) :: config
    type(NEBResult), intent(inout) :: result
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(OCINEBConfig), intent(in), optional, target :: oci
    type(ModelConfig), intent(in), optional, target :: model
    type(c_ptr), intent(in), optional :: user_data
    type(c_ptr) :: ud, pmodel, poci, handle

    call result%release()
    if (size(R_final) /= size(R_initial)) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'gpr_ocineb_search: R_initial and R_final differ in size')
      return
    end if
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    pmodel = c_null_ptr
    if (present(model)) pmodel = c_loc(model)
    poci = c_null_ptr
    if (present(oci)) poci = c_loc(oci)
    handle = c_gpr_ocineb_search(c_funloc(oracle), ud, atoms%get_handle(), &
        pmodel, R_initial, R_final, int(size(R_initial), c_int), &
        int(n_images, c_int), config, poci)
    call adopt_neb_result(handle, result, stat, errmsg)
  end subroutine

  !> GP-accelerated dimer search from R_init along orient_init (both
  !> 3*n_atoms). report%max_oracle_calls is read as a budget; the rest of
  !> report is filled. A search that stops unconverged succeeds with
  !> report%converged == 0.
  subroutine gpr_dimer_search(force, atoms, R_init, orient_init, config, &
      R_saddle, E_saddle, report, stat, errmsg, orient_out, user_data, &
      training)
    procedure(gpr_force_interface) :: force
    type(AtomsConfig), intent(in) :: atoms
    real(c_double), intent(in) :: R_init(:), orient_init(:)
    type(DimerConfig), intent(in) :: config
    real(c_double), intent(inout) :: R_saddle(:)
    real(c_double), intent(inout) :: E_saddle
    type(DimerReport), intent(inout) :: report
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    real(c_double), intent(inout), optional, target, contiguous :: &
        orient_out(:)
    type(c_ptr), intent(in), optional :: user_data
    ! Training-set bound and user row selection (ABI 1.28).
    type(TrainingConfig), intent(in), optional :: training
    type(TrainingConfig) :: bound
    type(c_ptr) :: ud, pot, orient
    integer(c_int) :: rc

    if (size(orient_init) /= size(R_init) .or. &
        size(R_saddle) /= size(R_init)) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'gpr_dimer_search: R_init, orient_init and R_saddle differ in size')
      return
    end if
    if (present(orient_out)) then
      if (size(orient_out) /= size(R_init)) then
        call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
            'gpr_dimer_search: orient_out differs in size from R_init')
        return
      end if
      orient = c_loc(orient_out)
    else
      orient = c_null_ptr
    end if
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    pot = c_gpr_potential_from_force(c_funloc(force), ud)
    if (.not. c_associated(pot)) then
      call report_status(GPR_ERR_INTERNAL, stat, errmsg)
      return
    end if
    report%struct_size = c_sizeof(report)
    if (present(training)) then
      bound = training
      bound%struct_size = c_sizeof(bound)
      rc = c_gpr_dimer_search_training(pot, atoms%get_handle(), R_init, &
          orient_init, config, bound, c_null_ptr, c_null_ptr, c_null_ptr, &
          0_c_int, R_saddle, E_saddle, orient, report)
    else
      rc = c_gpr_dimer_search_report(pot, atoms%get_handle(), R_init, &
          orient_init, config, c_null_ptr, c_null_ptr, c_null_ptr, 0_c_int, &
          R_saddle, E_saddle, orient, report)
    end if
    call c_gpr_potential_destroy(pot)
    call report_status(rc, stat, errmsg)
  end subroutine

  !> GP-accelerated dimer search via gpr_dimer_search (without DimerReport).
  subroutine gpr_dimer_search_raw(force, atoms, R_init, orient_init, config, &
      R_saddle, E_saddle, stat, errmsg, orient_out, curvature, n_force_calls, &
      n_gp_calls, user_data)
    procedure(gpr_force_interface) :: force
    type(AtomsConfig), intent(in) :: atoms
    real(c_double), intent(in) :: R_init(:), orient_init(:)
    type(DimerConfig), intent(in) :: config
    real(c_double), intent(inout) :: R_saddle(:)
    real(c_double), intent(inout) :: E_saddle
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    real(c_double), intent(inout), optional, target, contiguous :: &
        orient_out(:)
    real(c_double), intent(out), optional, target :: curvature
    integer, intent(out), optional :: n_force_calls, n_gp_calls
    type(c_ptr), intent(in), optional :: user_data
    type(c_ptr) :: ud, porient, pcurv, pfc, pgc
    integer(c_int), target :: fc_c, gc_c
    integer(c_int) :: rc

    if (size(orient_init) /= size(R_init) .or. &
        size(R_saddle) /= size(R_init)) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'gpr_dimer_search_raw: R_init, orient_init and R_saddle differ')
      return
    end if
    porient = c_null_ptr
    if (present(orient_out)) then
      if (size(orient_out) /= size(R_init)) then
        call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
            'gpr_dimer_search_raw: orient_out differs in size from R_init')
        return
      end if
      porient = c_loc(orient_out)
    end if
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    pcurv = c_null_ptr
    if (present(curvature)) pcurv = c_loc(curvature)
    pfc = c_null_ptr
    if (present(n_force_calls)) pfc = c_loc(fc_c)
    pgc = c_null_ptr
    if (present(n_gp_calls)) pgc = c_loc(gc_c)
    rc = c_gpr_dimer_search(c_funloc(force), ud, atoms%get_handle(), R_init, &
        orient_init, config, c_null_ptr, c_null_ptr, c_null_ptr, 0_c_int, &
        R_saddle, E_saddle, porient, pcurv, pfc, pgc)
    if (present(n_force_calls) .and. rc == GPR_SUCCESS) &
        n_force_calls = int(fc_c)
    if (present(n_gp_calls) .and. rc == GPR_SUCCESS) &
        n_gp_calls = int(gc_c)
    call report_status(rc, stat, errmsg)
  end subroutine

  !> GP-accelerated dimer search over a PotentialHandle.
  subroutine gpr_dimer_search_potential(pot, atoms, R_init, orient_init, &
      config, R_saddle, E_saddle, report, stat, errmsg, orient_out)
    type(PotentialHandle), intent(in) :: pot
    type(AtomsConfig), intent(in) :: atoms
    real(c_double), intent(in) :: R_init(:), orient_init(:)
    type(DimerConfig), intent(in) :: config
    real(c_double), intent(inout) :: R_saddle(:)
    real(c_double), intent(inout) :: E_saddle
    type(DimerReport), intent(inout), optional :: report
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    real(c_double), intent(inout), optional, target, contiguous :: &
        orient_out(:)
    type(c_ptr) :: porient
    integer(c_int) :: rc

    if (size(orient_init) /= size(R_init) .or. &
        size(R_saddle) /= size(R_init)) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'gpr_dimer_search_potential: R_init, orient_init and R_saddle differ')
      return
    end if
    porient = c_null_ptr
    if (present(orient_out)) then
      if (size(orient_out) /= size(R_init)) then
        call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
            'gpr_dimer_search_potential: orient_out differs in size')
        return
      end if
      porient = c_loc(orient_out)
    end if
    if (present(report)) then
      report%struct_size = c_sizeof(report)
      rc = c_gpr_dimer_search_report(pot%get_handle(), atoms%get_handle(), &
          R_init, orient_init, config, c_null_ptr, c_null_ptr, c_null_ptr, &
          0_c_int, R_saddle, E_saddle, porient, report)
    else
      rc = c_gpr_dimer_search_potential(pot%get_handle(), atoms%get_handle(), &
          R_init, orient_init, config, c_null_ptr, c_null_ptr, c_null_ptr, &
          0_c_int, R_saddle, E_saddle, porient, c_null_ptr, c_null_ptr, &
          c_null_ptr)
    end if
    call report_status(rc, stat, errmsg)
  end subroutine

  !> Set the inner surrogate L-BFGS step cap (default 200, must be >= 1)
  !> for the next gpr_minimize call on this thread. The request is
  !> consumed by that call, including when validation rejects it.
  subroutine gpr_minimize_request_max_inner_steps(max_inner_steps, stat, &
      errmsg)
    integer, intent(in) :: max_inner_steps
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    call report_status( &
        c_gpr_minimize_request_max_inner_steps(int(max_inner_steps, c_int)), &
        stat, errmsg)
  end subroutine

  !> GP-accelerated minimization from R_init. R_final, E_final and G_final
  !> are always an exact oracle evaluation at R_final (never a surrogate
  !> prediction or an averaged near-coincident row); converged is true when
  !> its gradient norm is below conv_tol. config%max_iter bounds outer
  !> surrogate-relaxation cycles (up to 200 inner steps each by default,
  !> or the cap set by gpr_minimize_request_max_inner_steps). The first
  !> failed oracle evaluation ends the run with GPR_ERR_ORACLE.
  subroutine gpr_minimize(oracle, R_init, atoms, config, R_final, E_final, &
      converged, n_oracle_calls, stat, errmsg, G_final, user_data)
    procedure(gpr_oracle_interface) :: oracle
    real(c_double), intent(in) :: R_init(:)
    type(AtomsConfig), intent(in) :: atoms
    type(MinimizeConfig), intent(in) :: config
    real(c_double), intent(inout) :: R_final(:)
    real(c_double), intent(inout) :: E_final
    logical, intent(out) :: converged
    integer, intent(out) :: n_oracle_calls
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    real(c_double), intent(inout), optional :: G_final(:)
    type(c_ptr), intent(in), optional :: user_data
    real(c_double), allocatable :: gradient(:)
    type(c_ptr) :: ud
    integer(c_int) :: rc, conv, calls

    converged = .false.
    n_oracle_calls = 0
    if (size(R_final) /= size(R_init)) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'gpr_minimize: R_init and R_final differ in size')
      return
    end if
    if (present(G_final)) then
      if (size(G_final) /= size(R_init)) then
        call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
            'gpr_minimize: G_final differs in size from R_init')
        return
      end if
    end if
    allocate(gradient(size(R_init)))
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    conv = 0
    calls = 0
    rc = c_gpr_minimize(c_funloc(oracle), ud, R_init, &
        int(size(R_init), c_int), atoms%get_handle(), config, R_final, &
        E_final, gradient, conv, calls)
    converged = conv /= 0
    n_oracle_calls = int(calls)
    if (present(G_final) .and. rc == GPR_SUCCESS) G_final = gradient
    call report_status(rc, stat, errmsg)
  end subroutine

  !> gp_minimize on a named or callback potential. The gradient is the
  !> negative of the potential force.
  subroutine gpr_minimize_potential(pot, atomic_nrs, box, R_init, atoms, &
      config, R_final, E_final, converged, n_oracle_calls, stat, errmsg, &
      G_final)
    type(PotentialHandle), intent(in) :: pot
    integer, intent(in) :: atomic_nrs(:)
    real(c_double), intent(in) :: box(9), R_init(:)
    type(AtomsConfig), intent(in) :: atoms
    type(MinimizeConfig), intent(in) :: config
    real(c_double), intent(inout) :: R_final(:)
    real(c_double), intent(inout) :: E_final
    logical, intent(out) :: converged
    integer, intent(out) :: n_oracle_calls
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    real(c_double), intent(inout), optional :: G_final(:)
    real(c_double), allocatable :: gradient(:)
    integer(c_int), allocatable :: z(:)
    integer(c_int) :: rc, conv, calls

    converged = .false.
    n_oracle_calls = 0
    if (size(R_final) /= size(R_init) .or. size(atomic_nrs) * 3 < size(R_init)) &
        then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'gpr_minimize_potential: extents do not match')
      return
    end if
    allocate(gradient(size(R_init)), z(size(atomic_nrs)))
    z = int(atomic_nrs, c_int)
    conv = 0
    calls = 0
    rc = c_gpr_minimize_potential(pot%get_handle(), z, box, R_init, &
        int(size(R_init), c_int), atoms%get_handle(), config, R_final, &
        E_final, gradient, conv, calls)
    converged = conv /= 0
    n_oracle_calls = int(calls)
    if (present(G_final) .and. rc == GPR_SUCCESS) G_final = gradient
    call report_status(rc, stat, errmsg)
  end subroutine

  ! =====================================================================
  ! Posterior-mean derivatives and harmonic prefactors (ABI 1.20)
  ! =====================================================================

  !> gpr_derivative_options_defaults() with struct_size set.
  function gpr_derivative_options_defaults() result(options)
    type(DerivativeOptions) :: options
    options = c_gpr_derivative_options_defaults()
    options%struct_size = c_sizeof(options)
  end function

  !> gpr_htst_options_defaults() with struct_size set.
  function gpr_htst_options_defaults() result(options)
    type(HTSTOptions) :: options
    options = c_gpr_htst_options_defaults()
    options%struct_size = c_sizeof(options)
  end function

  function derivative_options_or_defaults(options) result(o)
    type(DerivativeOptions), intent(in), optional :: options
    type(DerivativeOptions) :: o
    if (present(options)) then
      o = options
    else
      o = c_gpr_derivative_options_defaults()
    end if
    o%struct_size = c_sizeof(o)
  end function

  function htst_options_or_defaults(options) result(o)
    type(HTSTOptions), intent(in), optional :: options
    type(HTSTOptions) :: o
    if (present(options)) then
      o = options
    else
      o = c_gpr_htst_options_defaults()
    end if
    o%struct_size = c_sizeof(o)
  end function

  subroutine finish_derivative_report(local, rc, report, ierr)
    type(DerivativeReport), intent(in) :: local
    integer(c_int), intent(in) :: rc
    type(DerivativeReport), intent(inout), optional :: report
    integer, intent(out), optional :: ierr
    ! The C call writes the report only on success and out-of-support.
    if (present(report)) then
      if (rc == GPR_SUCCESS .or. rc == GPR_ERR_OUT_OF_SUPPORT) report = local
    end if
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Posterior-mean Hessians at n_points contiguous points: H_out holds
  !> n_points row-major n_coords x n_coords blocks. residuals (6 per
  !> point) receives the rigid-generator norms ||H g_k|| of the raw
  !> Hessian.
  subroutine gpmodel_mean_hessian_batch(self, R, n_points, n_coords, H_out, &
      options, residuals, report, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R(:)
    integer, intent(in) :: n_points, n_coords
    real(c_double), contiguous :: H_out(:)
    type(DerivativeOptions), intent(in), optional :: options
    real(c_double), intent(inout), contiguous, optional, target :: &
        residuals(:)
    type(DerivativeReport), intent(inout), optional :: report
    integer, intent(out), optional :: ierr
    type(DerivativeReport) :: local
    type(c_ptr) :: rptr
    integer(c_size_t) :: rlen
    integer(c_int) :: rc

    local%struct_size = c_sizeof(local)
    rptr = c_null_ptr
    rlen = 0
    if (present(residuals)) then
      rptr = c_loc(residuals)
      rlen = size(residuals, kind=c_size_t)
    end if
    rc = c_gpr_model_mean_hessian_batch_checked(self%handle, &
        derivative_options_or_defaults(options), R, &
        size(R, kind=c_size_t), int(n_points, c_int), &
        int(n_coords, c_int), H_out, size(H_out, kind=c_size_t), rptr, &
        rlen, local)
    call finish_derivative_report(local, rc, report, ierr)
  end subroutine

  !> Posterior-mean Hessian actions: V holds n_vectors vectors per point
  !> (point-major); Hv_out the same layout.
  subroutine gpmodel_mean_hessian_action_batch(self, R, n_points, n_coords, &
      V, n_vectors, Hv_out, options, report, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R(:), V(:)
    integer, intent(in) :: n_points, n_coords, n_vectors
    real(c_double), contiguous :: Hv_out(:)
    type(DerivativeOptions), intent(in), optional :: options
    type(DerivativeReport), intent(inout), optional :: report
    integer, intent(out), optional :: ierr
    type(DerivativeReport) :: local
    integer(c_int) :: rc

    local%struct_size = c_sizeof(local)
    rc = c_gpr_model_mean_hessian_action_batch_checked(self%handle, &
        derivative_options_or_defaults(options), R, &
        size(R, kind=c_size_t), int(n_points, c_int), &
        int(n_coords, c_int), V, size(V, kind=c_size_t), &
        int(n_vectors, c_int), Hv_out, size(Hv_out, kind=c_size_t), local)
    call finish_derivative_report(local, rc, report, ierr)
  end subroutine

  !> Posterior covariance of v_i^T H w_j, one (n_left*n_right)^2 block per
  !> point. A probabilistic estimate, not a bound.
  subroutine gpmodel_hessian_bilinear_covariance(self, R, n_points, &
      n_coords, V, n_left, W, n_right, cov_out, options, report, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R(:), V(:), W(:)
    integer, intent(in) :: n_points, n_coords, n_left, n_right
    real(c_double), contiguous :: cov_out(:)
    type(DerivativeOptions), intent(in), optional :: options
    type(DerivativeReport), intent(inout), optional :: report
    integer, intent(out), optional :: ierr
    type(DerivativeReport) :: local
    integer(c_int) :: rc

    local%struct_size = c_sizeof(local)
    rc = c_gpr_model_hessian_bilinear_covariance_checked(self%handle, &
        derivative_options_or_defaults(options), R, &
        size(R, kind=c_size_t), int(n_points, c_int), &
        int(n_coords, c_int), V, size(V, kind=c_size_t), &
        int(n_left, c_int), W, size(W, kind=c_size_t), &
        int(n_right, c_int), cov_out, size(cov_out, kind=c_size_t), local)
    call finish_derivative_report(local, rc, report, ierr)
  end subroutine

  !> Posterior variance of tr(A dH) for one symmetric A per point.
  subroutine gpmodel_hessian_trace_variance(self, R, n_points, n_coords, A, &
      var_out, options, report, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R(:), A(:)
    integer, intent(in) :: n_points, n_coords
    real(c_double), contiguous :: var_out(:)
    type(DerivativeOptions), intent(in), optional :: options
    type(DerivativeReport), intent(inout), optional :: report
    integer, intent(out), optional :: ierr
    type(DerivativeReport) :: local
    integer(c_int) :: rc

    local%struct_size = c_sizeof(local)
    rc = c_gpr_model_hessian_trace_variance_checked(self%handle, &
        derivative_options_or_defaults(options), R, &
        size(R, kind=c_size_t), int(n_points, c_int), &
        int(n_coords, c_int), A, size(A, kind=c_size_t), var_out, &
        size(var_out, kind=c_size_t), local)
    call finish_derivative_report(local, rc, report, ierr)
  end subroutine

  !> Posterior variance of the energy and of each gradient component.
  subroutine gpmodel_posterior_variance_batch(self, R, n_points, n_coords, &
      var_E, var_G, options, report, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R(:)
    integer, intent(in) :: n_points, n_coords
    real(c_double), contiguous :: var_E(:), var_G(:)
    type(DerivativeOptions), intent(in), optional :: options
    type(DerivativeReport), intent(inout), optional :: report
    integer, intent(out), optional :: ierr
    type(DerivativeReport) :: local
    integer(c_int) :: rc

    local%struct_size = c_sizeof(local)
    rc = c_gpr_model_posterior_variance_batch_checked(self%handle, &
        derivative_options_or_defaults(options), R, &
        size(R, kind=c_size_t), int(n_points, c_int), &
        int(n_coords, c_int), var_E, size(var_E, kind=c_size_t), var_G, &
        size(var_G, kind=c_size_t), local)
    call finish_derivative_report(local, rc, report, ierr)
  end subroutine

  !> Joint latent posterior covariance of the energy and gradient channels
  !> over n_points points. cov_out holds the symmetric matrix of order
  !> n_points*(1+n_coords): every energy first, then each gradient column.
  !> It carries no observation noise and no calibration, so its diagonal is
  !> not posterior_variance_batch.
  subroutine gpmodel_posterior_covariance_batch(self, R, n_points, n_coords, &
      cov_out, options, report, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R(:)
    integer, intent(in) :: n_points, n_coords
    real(c_double), contiguous :: cov_out(:)
    type(DerivativeOptions), intent(in), optional :: options
    type(DerivativeReport), intent(inout), optional :: report
    integer, intent(out), optional :: ierr
    type(DerivativeReport) :: local
    integer(c_int) :: rc

    local%struct_size = c_sizeof(local)
    rc = c_gpr_model_posterior_covariance_batch_checked(self%handle, &
        derivative_options_or_defaults(options), R, &
        size(R, kind=c_size_t), int(n_points, c_int), &
        int(n_coords, c_int), cov_out, size(cov_out, kind=c_size_t), local)
    call finish_derivative_report(local, rc, report, ierr)
  end subroutine

  !> Condition on n_new oracle rows at fixed hyperparameters, then predict
  !> energy, gradient and their variances at n_query points. When H_new or
  !> hvp is supplied, the fixed-point Hessian is validated and used in
  !> subsequent Vineyard prefactor calculations at R_new.
  subroutine gpmodel_condition_fixed(self, R_new, E_new, G_new, n_new, &
      R_query, n_query, n_coords, E_out, G_out, var_E, var_G, options, &
      report, ierr, H_new, hvp, user_data)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R_new(:), E_new(:), G_new(:)
    real(c_double), intent(in), contiguous :: R_query(:)
    integer, intent(in) :: n_new, n_query, n_coords
    real(c_double), contiguous :: E_out(:), G_out(:), var_E(:), var_G(:)
    type(DerivativeOptions), intent(in), optional :: options
    type(DerivativeReport), intent(inout), optional :: report
    integer, intent(out), optional :: ierr
    real(c_double), intent(in), contiguous, optional, target :: H_new(:)
    procedure(gpr_hvp_interface), optional :: hvp
    type(c_ptr), intent(in), optional :: user_data
    type(DerivativeReport) :: local
    integer(c_int) :: rc

    if (present(H_new) .or. present(hvp)) then
      call gpmodel_condition_fixed_hessian(self, R_new, E_new, G_new, n_new, &
          R_query, n_query, n_coords, E_out, G_out, var_E, var_G, H_new, &
          hvp, user_data, options, report, ierr)
      return
    end if
    local%struct_size = c_sizeof(local)
    rc = c_gpr_model_condition_fixed_checked(self%handle, &
        derivative_options_or_defaults(options), R_new, &
        size(R_new, kind=c_size_t), E_new, size(E_new, kind=c_size_t), &
        G_new, size(G_new, kind=c_size_t), int(n_new, c_int), R_query, &
        size(R_query, kind=c_size_t), int(n_query, c_int), &
        int(n_coords, c_int), E_out, size(E_out, kind=c_size_t), G_out, &
        size(G_out, kind=c_size_t), var_E, size(var_E, kind=c_size_t), &
        var_G, size(var_G, kind=c_size_t), local)
    call finish_derivative_report(local, rc, report, ierr)
  end subroutine

  !> Condition on a fixed point with an optional exact Hessian H_new or
  !> Hessian-vector-product callback hvp, then predict at n_query points.
  subroutine gpmodel_condition_fixed_hessian(self, R_new, E_new, G_new, &
      n_new, R_query, n_query, n_coords, E_out, G_out, var_E, var_G, H_new, &
      hvp, user_data, options, report, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in), contiguous :: R_new(:), E_new(:), G_new(:)
    real(c_double), intent(in), contiguous :: R_query(:)
    integer, intent(in) :: n_new, n_query, n_coords
    real(c_double), contiguous :: E_out(:), G_out(:), var_E(:), var_G(:)
    real(c_double), intent(in), contiguous, optional, target :: H_new(:)
    procedure(gpr_hvp_interface), optional :: hvp
    type(c_ptr), intent(in), optional :: user_data
    type(DerivativeOptions), intent(in), optional :: options
    type(DerivativeReport), intent(inout), optional :: report
    integer, intent(out), optional :: ierr
    type(DerivativeReport) :: local
    type(c_ptr) :: h_ptr, uptr
    type(c_funptr) :: fptr
    integer(c_size_t) :: h_len
    integer(c_int) :: rc

    h_ptr = c_null_ptr
    h_len = 0
    if (present(H_new)) then
      h_ptr = c_loc(H_new)
      h_len = size(H_new, kind=c_size_t)
    end if
    fptr = c_null_funptr
    if (present(hvp)) fptr = c_funloc(hvp)
    uptr = c_null_ptr
    if (present(user_data)) uptr = user_data
    local%struct_size = c_sizeof(local)
    rc = c_gpr_model_condition_fixed_hessian_checked(self%handle, &
        derivative_options_or_defaults(options), R_new, &
        size(R_new, kind=c_size_t), E_new, size(E_new, kind=c_size_t), &
        G_new, size(G_new, kind=c_size_t), int(n_new, c_int), h_ptr, &
        h_len, fptr, uptr, R_query, size(R_query, kind=c_size_t), &
        int(n_query, c_int), int(n_coords, c_int), E_out, &
        size(E_out, kind=c_size_t), G_out, size(G_out, kind=c_size_t), &
        var_E, size(var_E, kind=c_size_t), var_G, &
        size(var_G, kind=c_size_t), local)
    call finish_derivative_report(local, rc, report, ierr)
  end subroutine

  subroutine htst_output_pointers(frequencies, measured, fptr, flen, mptr, &
      mlen)
    real(c_double), intent(inout), contiguous, optional, target :: &
        frequencies(:)
    integer(c_int), intent(inout), contiguous, optional, target :: &
        measured(:)
    type(c_ptr), intent(out) :: fptr, mptr
    integer(c_size_t), intent(out) :: flen, mlen
    fptr = c_null_ptr
    mptr = c_null_ptr
    flen = 0
    mlen = 0
    if (present(frequencies)) then
      fptr = c_loc(frequencies)
      flen = size(frequencies, kind=c_size_t)
    end if
    if (present(measured)) then
      mptr = c_loc(measured)
      mlen = size(measured, kind=c_size_t)
    end if
  end subroutine

  !> The half of a caller's row-major Hessian H at x. masses holds one
  !> value per moving atom; absent means unit masses.
  subroutine gpr_htst_half_from_hessian(H, x, kind, half, options, masses, &
      frequencies, stat, errmsg)
    real(c_double), intent(in), contiguous :: H(:), x(:)
    integer, intent(in) :: kind
    type(HTSTHalf), intent(inout) :: half
    type(HTSTOptions), intent(in), optional :: options
    real(c_double), intent(in), contiguous, optional, target :: masses(:)
    real(c_double), intent(inout), contiguous, optional, target :: &
        frequencies(:)
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(c_ptr) :: mass_ptr, fptr, mptr
    integer(c_size_t) :: mass_len, flen, mlen
    integer(c_int) :: n_masses

    mass_ptr = c_null_ptr
    mass_len = 0
    n_masses = 0
    if (present(masses)) then
      mass_ptr = c_loc(masses)
      mass_len = size(masses, kind=c_size_t)
      n_masses = int(size(masses), c_int)
    end if
    call htst_output_pointers(frequencies=frequencies, fptr=fptr, &
        flen=flen, mptr=mptr, mlen=mlen)
    half%struct_size = c_sizeof(half)
    call report_status(c_gpr_htst_half_from_hessian_checked( &
        htst_options_or_defaults(options), mass_ptr, mass_len, n_masses, &
        H, size(H, kind=c_size_t), x, size(x, kind=c_size_t), &
        int(size(x), c_int), int(kind, c_int), fptr, flen, half), stat, &
        errmsg)
  end subroutine

  !> The half at x from a trained model and an oracle; the options' mode
  !> says which of the two it needs. measured receives one flag per
  !> frequency: 1 for an oracle-measured mode.
  subroutine gpr_htst_half(x, kind, half, model, oracle, options, masses, &
      frequencies, measured, stat, errmsg, user_data)
    real(c_double), intent(in), contiguous :: x(:)
    integer, intent(in) :: kind
    type(HTSTHalf), intent(inout) :: half
    class(GPModel), intent(in), optional :: model
    procedure(gpr_oracle_interface), optional :: oracle
    type(HTSTOptions), intent(in), optional :: options
    real(c_double), intent(in), contiguous, optional, target :: masses(:)
    real(c_double), intent(inout), contiguous, optional, target :: &
        frequencies(:)
    integer(c_int), intent(inout), contiguous, optional, target :: &
        measured(:)
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(c_ptr), intent(in), optional :: user_data
    type(c_ptr) :: handle, ud, mass_ptr, fptr, mptr
    type(c_funptr) :: fn
    integer(c_size_t) :: mass_len, flen, mlen
    integer(c_int) :: n_masses

    handle = c_null_ptr
    if (present(model)) handle = model%handle
    fn = c_null_funptr
    if (present(oracle)) fn = c_funloc(oracle)
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
    mass_ptr = c_null_ptr
    mass_len = 0
    n_masses = 0
    if (present(masses)) then
      mass_ptr = c_loc(masses)
      mass_len = size(masses, kind=c_size_t)
      n_masses = int(size(masses), c_int)
    end if
    call htst_output_pointers(frequencies, measured, fptr, flen, mptr, mlen)
    half%struct_size = c_sizeof(half)
    call report_status(c_gpr_htst_half_checked(handle, fn, ud, &
        htst_options_or_defaults(options), mass_ptr, mass_len, n_masses, &
        x, size(x, kind=c_size_t), int(size(x), c_int), int(kind, c_int), &
        fptr, flen, mptr, mlen, half), stat, errmsg)
  end subroutine

  !> ln nu = minimum%ln_sum - saddle%ln_sum and its GP-variance spread.
  subroutine gpr_htst_ln_prefactor(minimum, saddle, ln_nu, ln_nu_std, stat, &
      errmsg)
    type(HTSTHalf), intent(in) :: minimum, saddle
    real(c_double), intent(out) :: ln_nu
    real(c_double), intent(out), optional :: ln_nu_std
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    real(c_double) :: spread

    ln_nu = 0.0d0
    spread = 0.0d0
    call report_status(c_gpr_htst_ln_prefactor(minimum, saddle, ln_nu, &
        spread), stat, errmsg)
    if (present(ln_nu_std)) ln_nu_std = spread
  end subroutine

  !> Opt this thread's later searches into prefactor halves. Absent
  !> options set enabled and the surrogate. Searches stay off until this call.
  subroutine gpr_request_prefactor(options, masses, stat, errmsg)
    type(HTSTOptions), intent(in), optional, target :: options
    real(c_double), intent(in), contiguous, optional, target :: masses(:)
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(HTSTOptions), target :: local
    type(c_ptr) :: optr, mass_ptr
    integer(c_int) :: n_masses

    optr = c_null_ptr
    if (present(options)) then
      local = options
      local%struct_size = c_sizeof(local)
      optr = c_loc(local)
    end if
    mass_ptr = c_null_ptr
    n_masses = 0
    if (present(masses)) then
      mass_ptr = c_loc(masses)
      n_masses = int(size(masses), c_int)
    end if
    call report_status(c_gpr_request_prefactor(optr, mass_ptr, n_masses), &
        stat, errmsg)
  end subroutine

  !> A half (GPR_HTST_REACTANT, TRANSITION or PRODUCT) of the last search
  !> on this thread. n_coords is required with frequencies or measured.
  subroutine gpr_search_prefactor(point, half, frequencies, measured, &
      n_coords, stat, errmsg)
    integer, intent(in) :: point
    type(HTSTHalf), intent(inout) :: half
    real(c_double), intent(inout), contiguous, optional, target :: &
        frequencies(:)
    integer(c_int), intent(inout), contiguous, optional, target :: &
        measured(:)
    integer, intent(in), optional :: n_coords
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(c_ptr) :: fptr, mptr
    integer(c_size_t) :: flen, mlen
    integer(c_int) :: n

    call htst_output_pointers(frequencies, measured, fptr, flen, mptr, mlen)
    n = 0
    if (present(n_coords)) n = int(n_coords, c_int)
    half%struct_size = c_sizeof(half)
    call report_status(c_gpr_search_prefactor_checked(int(point, c_int), &
        half, fptr, flen, mptr, mlen, n), stat, errmsg)
  end subroutine

  !> A half of this GP NEB result, as gpr_search_prefactor.
  subroutine neb_prefactor(self, point, half, frequencies, measured, &
      n_coords, stat, errmsg)
    class(NEBResult), intent(in) :: self
    integer, intent(in) :: point
    type(HTSTHalf), intent(inout) :: half
    real(c_double), intent(inout), contiguous, optional, target :: &
        frequencies(:)
    integer(c_int), intent(inout), contiguous, optional, target :: &
        measured(:)
    integer, intent(in), optional :: n_coords
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(c_ptr) :: fptr, mptr
    integer(c_size_t) :: flen, mlen
    integer(c_int) :: n

    call htst_output_pointers(frequencies, measured, fptr, flen, mptr, mlen)
    n = 0
    if (present(n_coords)) n = int(n_coords, c_int)
    half%struct_size = c_sizeof(half)
    call report_status(c_gpr_neb_result_prefactor_checked(self%handle, &
        int(point, c_int), half, fptr, flen, mptr, mlen, n), stat, errmsg)
  end subroutine

  ! ===================================================================
  ! Free-energy surrogate (ABI 1.23)
  ! ===================================================================

  !> gpr_fes_config_init() of the loaded library.
  function fes_config_defaults() result(config)
    type(FESConfig) :: config
    integer(c_int) :: rc
    rc = c_gpr_fes_config_init(config, c_sizeof(config))
    call report_status(rc)
  end function

  !> gpr_fes_rate_config_init() of the loaded library.
  function fes_rate_config_defaults() result(config)
    type(FESRateConfig) :: config
    integer(c_int) :: rc
    rc = c_gpr_fes_rate_config_init(config, c_sizeof(config))
    call report_status(rc)
  end function

  !> Noise variances from relative sample weights; an approximation that
  !> ignores correlation between samples (see the C reference). noise_var
  !> has one entry per weight.
  subroutine fes_noise_from_weights(weights, reference_variance, &
      min_relative_weight, noise_var, stat, errmsg)
    real(c_double), intent(in), contiguous :: weights(:)
    real(c_double), intent(in) :: reference_variance, min_relative_weight
    real(c_double), intent(inout) :: noise_var(:)
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    integer(c_int) :: rc
    real(c_double), allocatable :: out(:)

    if (size(noise_var) /= size(weights)) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'fes_noise_from_weights: noise_var needs one entry per weight')
      return
    end if
    allocate(out(size(noise_var)))
    rc = c_gpr_fes_noise_from_weights_checked(weights, &
        int(size(weights), c_size_t), reference_variance, &
        min_relative_weight, out, int(size(out), c_size_t), &
        int(size(weights), c_int))
    if (rc == GPR_SUCCESS) noise_var = out
    call report_status(rc, stat, errmsg)
  end subroutine

  !> Create a surrogate; absent configurations take the library defaults.
  !> grad_noise_var(dimension) is added to each observed gradient component;
  !> absent, the library divides the value noise by the squared spread of
  !> the training points along each coordinate.
  function fes_constructor(dimension, model_config, fes_config, &
      grad_noise_var, stat, errmsg) result(self)
    integer, intent(in) :: dimension
    type(ModelConfig), intent(in), optional :: model_config
    type(FESConfig), intent(in), optional :: fes_config
    real(c_double), intent(in), optional :: grad_noise_var(:)
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(FESSurrogate) :: self
    type(ModelConfig) :: model
    type(FESConfig) :: fes
    real(c_double), allocatable, target :: noise(:)
    type(c_ptr) :: noise_ptr
    integer(c_size_t) :: noise_len
    integer(c_int) :: rc

    if (present(model_config)) then
      model = model_config
    else
      model = c_gpr_model_config_defaults()
    end if
    if (present(fes_config)) then
      fes = fes_config
    else
      rc = c_gpr_fes_config_init(fes, c_sizeof(fes))
    end if
    noise_ptr = c_null_ptr
    noise_len = 0
    if (present(grad_noise_var)) then
      noise = grad_noise_var
      noise_ptr = c_loc(noise)
      noise_len = size(noise, kind=c_size_t)
    end if
    self%handle = c_gpr_fes_create(int(dimension, c_int), model, fes, &
        noise_ptr, noise_len)
    if (c_associated(self%handle)) then
      allocate(self%references, source=1)
      rc = GPR_SUCCESS
    else
      rc = failed_status()
    end if
    call report_status(rc, stat, errmsg)
  end function

  function fes_dimension(self) result(n)
    class(FESSurrogate), intent(in) :: self
    integer :: n
    n = int(c_gpr_fes_dimension(self%handle))
  end function

  function fes_n_observations(self) result(n)
    class(FESSurrogate), intent(in) :: self
    integer :: n
    n = int(c_gpr_fes_n_observations(self%handle))
  end function

  !> Train on F at the columns of s. grad_F and grad_noise_var must
  !> have the shape of s (dimension x n). grad_present (n) is with them,
  !> or all three are absent. Any other shape is rejected.
  subroutine fes_train(self, s, F, F_noise_var, grad_F, grad_noise_var, &
      grad_present, stat, errmsg)
    class(FESSurrogate), intent(inout) :: self
    real(c_double), intent(in), contiguous :: s(:,:), F(:)
    real(c_double), intent(in), optional :: F_noise_var(:)
    real(c_double), intent(in), optional :: grad_F(:,:), grad_noise_var(:,:)
    logical, intent(in), optional :: grad_present(:)
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    real(c_double), allocatable, target :: noise(:), grad(:,:), grad_noise(:,:)
    integer(c_int8_t), allocatable, target :: flags(:)
    type(c_ptr) :: noise_ptr, grad_ptr, grad_noise_ptr, flags_ptr
    integer(c_size_t) :: noise_len, grad_len, grad_noise_len, flags_len
    integer(c_int) :: rc

    noise_ptr = c_null_ptr
    noise_len = 0
    if (present(F_noise_var)) then
      noise = F_noise_var
      noise_ptr = c_loc(noise)
      noise_len = size(noise, kind=c_size_t)
    end if
    grad_ptr = c_null_ptr
    grad_noise_ptr = c_null_ptr
    flags_ptr = c_null_ptr
    grad_len = 0
    grad_noise_len = 0
    flags_len = 0
    if (present(grad_F)) then
      grad = grad_F
      grad_ptr = c_loc(grad)
      grad_len = size(grad, kind=c_size_t)
    end if
    if (present(grad_noise_var)) then
      grad_noise = grad_noise_var
      grad_noise_ptr = c_loc(grad_noise)
      grad_noise_len = size(grad_noise, kind=c_size_t)
    end if
    if (present(grad_present)) then
      allocate(flags(size(grad_present)))
      flags = 0_c_int8_t
      where (grad_present) flags = 1_c_int8_t
      flags_ptr = c_loc(flags)
      flags_len = size(flags, kind=c_size_t)
    end if
    if (size(s, 2) /= size(F)) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'FESSurrogate%train: s needs one column per F')
      return
    end if
    if (present(grad_F)) then
      if (any(shape(grad_F) /= shape(s))) then
        call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
            'FESSurrogate%train: grad_F needs the shape of s')
        return
      end if
    end if
    if (present(grad_noise_var)) then
      if (any(shape(grad_noise_var) /= shape(s))) then
        call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
            'FESSurrogate%train: grad_noise_var needs the shape of s')
        return
      end if
    end if
    rc = c_gpr_fes_train_checked(self%handle, s, size(s, kind=c_size_t), F, &
        size(F, kind=c_size_t), noise_ptr, noise_len, grad_ptr, grad_len, &
        grad_noise_ptr, grad_noise_len, flags_ptr, flags_len, &
        int(size(F), c_int), int(size(s, 1), c_int))
    call report_status(rc, stat, errmsg)
  end subroutine

  !> Posterior mean F(n) at the n columns of s, with the mean gradient
  !> grad_F(dimension, n) and the latent variance var_F(n) when present.
  !> Outputs of any other shape are rejected unwritten.
  subroutine fes_predict(self, s, F, grad_F, var_F, stat, errmsg)
    class(FESSurrogate), intent(in) :: self
    real(c_double), intent(in), contiguous :: s(:,:)
    real(c_double), intent(inout) :: F(:)
    real(c_double), intent(inout), optional :: grad_F(:,:), var_F(:)
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    real(c_double), allocatable :: mean(:)
    real(c_double), allocatable, target :: grad(:,:), var(:)
    type(c_ptr) :: grad_ptr, var_ptr
    integer(c_size_t) :: grad_len, var_len
    integer(c_int) :: rc

    if (size(F) /= size(s, 2)) then
      call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
          'FESSurrogate%predict: F needs one entry per column of s')
      return
    end if
    if (present(grad_F)) then
      if (any(shape(grad_F) /= shape(s))) then
        call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
            'FESSurrogate%predict: grad_F needs the shape of s')
        return
      end if
    end if
    if (present(var_F)) then
      if (size(var_F) /= size(s, 2)) then
        call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
            'FESSurrogate%predict: var_F needs one entry per column of s')
        return
      end if
    end if
    allocate(mean(size(F)))
    grad_ptr = c_null_ptr
    var_ptr = c_null_ptr
    grad_len = 0
    var_len = 0
    if (present(grad_F)) then
      allocate(grad(size(grad_F, 1), size(grad_F, 2)))
      grad_ptr = c_loc(grad)
      grad_len = size(grad, kind=c_size_t)
    end if
    if (present(var_F)) then
      allocate(var(size(var_F)))
      var_ptr = c_loc(var)
      var_len = size(var, kind=c_size_t)
    end if
    rc = c_gpr_fes_predict_batch_checked(self%handle, s, &
        size(s, kind=c_size_t), mean, size(mean, kind=c_size_t), grad_ptr, &
        grad_len, var_ptr, var_len, int(size(s, 2), c_int), &
        int(size(s, 1), c_int))
    if (rc == GPR_SUCCESS) then
      F = mean
      if (present(grad_F)) grad_F = grad
      if (present(var_F)) var_F = var
    end if
    call report_status(rc, stat, errmsg)
  end subroutine

  !> Posterior-sampled Kramers rate along the columns of path. The indices
  !> are 1-based; diffusion(dimension) is the diagonal of the diffusion
  !> tensor.
  subroutine fes_rate_path(self, path, reactant, product, diffusion, config, &
      report, stat, errmsg)
    class(FESSurrogate), intent(in) :: self
    real(c_double), intent(in), contiguous :: path(:,:)
    integer, intent(in) :: reactant, product
    real(c_double), intent(in), contiguous :: diffusion(:)
    type(FESRateConfig), intent(in) :: config
    type(FESRateReport), intent(inout) :: report
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(FESRateReport) :: result
    integer(c_int) :: rc

    result%struct_size = c_sizeof(result)
    rc = c_gpr_fes_rate_path_checked(self%handle, path, &
        size(path, kind=c_size_t), int(size(path, 2), c_int), &
        int(size(path, 1), c_int), int(reactant - 1, c_int), &
        int(product - 1, c_int), diffusion, size(diffusion, kind=c_size_t), &
        config, result)
    if (rc == GPR_SUCCESS) report = result
    call report_status(rc, stat, errmsg)
  end subroutine

  function fes_is_valid(self) result(valid)
    class(FESSurrogate), intent(in) :: self
    logical :: valid
    valid = c_associated(self%handle)
  end function

  function fes_get_handle(self) result(h)
    class(FESSurrogate), intent(in) :: self
    type(c_ptr) :: h
    h = self%handle
  end function

  !> Assignment shares the handle; each wrapper releases its own reference.
  impure elemental subroutine fes_assign(self, other)
    class(FESSurrogate), intent(inout) :: self
    type(FESSurrogate), intent(in) :: other
    type(c_ptr) :: handle
    integer, pointer :: references

    if (associated(self%references, other%references)) return
    handle = other%handle
    references => other%references
    if (associated(references)) references = references + 1
    call self%release()
    self%handle = handle
    self%references => references
  end subroutine

  subroutine fes_release(self)
    class(FESSurrogate), intent(inout) :: self
    if (associated(self%references)) then
      self%references = self%references - 1
      if (self%references == 0) then
        call c_gpr_fes_destroy(self%handle)
        deallocate(self%references)
      end if
    end if
    self%handle = c_null_ptr
    nullify(self%references)
  end subroutine

  impure elemental subroutine fes_finalize(self)
    type(FESSurrogate), intent(inout) :: self
    call self%release()
  end subroutine

end module gpridge
