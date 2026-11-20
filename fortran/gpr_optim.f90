! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers
!
! Ergonomic Fortran module for gpr_optim.
! Wraps the C API with derived types, type-bound procedures, and finalizers.

module gpr_optim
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
  integer(c_int), parameter, public :: GPR_ERR_INTERNAL     = -99

  !> C ABI version this module was written against (gpr_optim_c.h).
  integer(c_int), parameter, public :: GPR_C_ABI_MAJOR = 1
  integer(c_int), parameter, public :: GPR_C_ABI_MINOR = 17

  ! Expert merge rules (gpr_expert_merge_t, ABI 1.15)
  integer(c_int), parameter, public :: GPR_EXPERT_POE  = 0
  integer(c_int), parameter, public :: GPR_EXPERT_GPOE = 1
  integer(c_int), parameter, public :: GPR_EXPERT_BCM  = 2
  integer(c_int), parameter, public :: GPR_EXPERT_RBCM = 3

  ! Kennedy-O'Hagan kernel families (gpr_koh_kernel_t, ABI 1.15)
  integer(c_int), parameter, public :: GPR_KOH_KERNEL_SE       = 0
  integer(c_int), parameter, public :: GPR_KOH_KERNEL_MATERN52 = 1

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

  ! =====================================================================
  ! Enum values
  ! =====================================================================

  ! Model type enumerators
  integer(c_int), parameter, public :: GPR_MODEL_GP = 0
  integer(c_int), parameter, public :: GPR_MODEL_TP = 1

  ! Optimization algorithms
  integer(c_int), parameter, public :: GPR_OPT_SCG        = 0
  integer(c_int), parameter, public :: GPR_OPT_FACTORIZED = 2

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
  end interface

  abstract interface
    !> gpr_warp_fn: the warp y = w(x) of one coordinate and dy = w'(x).
    subroutine gpr_warp_interface(x, y, dy, user_data) bind(C)
      import :: c_double, c_ptr
      real(c_double), value :: x
      real(c_double), intent(out) :: y, dy
      type(c_ptr), value :: user_data
    end subroutine

    !> gpr_feature_fn: n_feat features phi(x) of n_in inputs and their
    !> row-major n_feat by n_in Jacobian.
    subroutine gpr_feature_interface(x, n_in, phi, n_feat, jacobian, &
        user_data) bind(C)
      import :: c_double, c_int, c_ptr
      integer(c_int), value :: n_in, n_feat
      real(c_double), intent(in) :: x(n_in)
      real(c_double), intent(out) :: phi(n_feat), jacobian(n_feat * n_in)
      type(c_ptr), value :: user_data
    end subroutine
  end interface

  public :: gpr_oracle_interface, gpr_force_interface
  public :: gpr_force_with_uncertainty_interface
  public :: gpr_warp_interface, gpr_feature_interface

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

    integer(c_long) function c_gpr_prior_evaluations() &
        bind(C, name='gpr_prior_evaluations')
      import :: c_long
    end function

    integer(c_int) function c_gpr_set_linalg_mode(mode) &
        bind(C, name='gpr_set_linalg_mode')
      import :: c_int, c_char
      character(kind=c_char), intent(in) :: mode(*)
    end function

    type(c_ptr) function c_gpr_linalg_mode() bind(C, name='gpr_linalg_mode')
      import :: c_ptr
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

    integer(c_int) function c_gpr_set_library_serial(enabled) &
        bind(C, name='gpr_set_library_serial')
      import :: c_int
      integer(c_int), value :: enabled
    end function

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

    type(c_ptr) function c_gpr_kernel_squared_exponential(lengths, n, &
        variance) bind(C, name='gpr_kernel_squared_exponential')
      import :: c_ptr, c_int, c_double
      real(c_double), intent(in) :: lengths(*)
      integer(c_int), value :: n
      real(c_double), value :: variance
    end function

    type(c_ptr) function c_gpr_kernel_matern52(lengths, n, variance) &
        bind(C, name='gpr_kernel_matern52')
      import :: c_ptr, c_int, c_double
      real(c_double), intent(in) :: lengths(*)
      integer(c_int), value :: n
      real(c_double), value :: variance
    end function

    type(c_ptr) function c_gpr_kernel_constant(variance, dimension) &
        bind(C, name='gpr_kernel_constant')
      import :: c_ptr, c_int, c_double
      real(c_double), value :: variance
      integer(c_int), value :: dimension
    end function

    type(c_ptr) function c_gpr_kernel_linear(variances, offset, n) &
        bind(C, name='gpr_kernel_linear')
      import :: c_ptr, c_int, c_double
      real(c_double), intent(in) :: variances(*)
      type(c_ptr), value :: offset
      integer(c_int), value :: n
    end function

    type(c_ptr) function c_gpr_kernel_sum(left, right) &
        bind(C, name='gpr_kernel_sum')
      import :: c_ptr
      type(c_ptr), value :: left, right
    end function

    type(c_ptr) function c_gpr_kernel_product(left, right) &
        bind(C, name='gpr_kernel_product')
      import :: c_ptr
      type(c_ptr), value :: left, right
    end function

    type(c_ptr) function c_gpr_kernel_scale(scale, kernel) &
        bind(C, name='gpr_kernel_scale')
      import :: c_ptr, c_double
      real(c_double), value :: scale
      type(c_ptr), value :: kernel
    end function

    type(c_ptr) function c_gpr_kernel_active_dims(kernel, dims, n_dims, &
        ambient_dim) bind(C, name='gpr_kernel_active_dims')
      import :: c_ptr, c_int
      type(c_ptr), value :: kernel
      integer(c_int), intent(in) :: dims(*)
      integer(c_int), value :: n_dims, ambient_dim
    end function

    type(c_ptr) function c_gpr_kernel_species_active_dims(kernel, atoms, &
        atomic_number) bind(C, name='gpr_kernel_species_active_dims')
      import :: c_ptr, c_int
      type(c_ptr), value :: kernel, atoms
      integer(c_int), value :: atomic_number
    end function

    type(c_ptr) function c_gpr_kernel_warp(kernel, warp, user) &
        bind(C, name='gpr_kernel_warp')
      import :: c_ptr, c_funptr
      type(c_ptr), value :: kernel, user
      type(c_funptr), value :: warp
    end function

    type(c_ptr) function c_gpr_kernel_change_of_variables(feature_kernel, &
        n_in, n_feat, feature, user) &
        bind(C, name='gpr_kernel_change_of_variables')
      import :: c_ptr, c_funptr, c_int
      type(c_ptr), value :: feature_kernel, user
      integer(c_int), value :: n_in, n_feat
      type(c_funptr), value :: feature
    end function

    type(c_ptr) function c_gpr_kernel_inverse_distance(feature_kernel, atoms) &
        bind(C, name='gpr_kernel_inverse_distance')
      import :: c_ptr
      type(c_ptr), value :: feature_kernel, atoms
    end function

    type(c_ptr) function c_gpr_kernel_invariant_swap(kernel, i, j, dimension) &
        bind(C, name='gpr_kernel_invariant_swap')
      import :: c_ptr, c_int
      type(c_ptr), value :: kernel
      integer(c_int), value :: i, j, dimension
    end function

    type(c_ptr) function c_gpr_kernel_periodize(kernel, shifts, shifts_len, &
        n_shifts, dimension) bind(C, name='gpr_kernel_periodize')
      import :: c_ptr, c_int, c_double, c_size_t
      type(c_ptr), value :: kernel
      real(c_double), intent(in) :: shifts(*)
      integer(c_size_t), value :: shifts_len
      integer(c_int), value :: n_shifts, dimension
    end function

    subroutine c_gpr_kernel_destroy(kernel) bind(C, name='gpr_kernel_destroy')
      import :: c_ptr
      type(c_ptr), value :: kernel
    end subroutine

    integer(c_int) function c_gpr_kernel_covariance_checked(kernel, left, &
        left_len, n_left, right, right_len, n_right, n_cols, left_channel, &
        right_channel, out, out_len) &
        bind(C, name='gpr_kernel_covariance_checked')
      import :: c_ptr, c_int, c_size_t, c_double
      type(c_ptr), value :: kernel
      real(c_double), intent(in) :: left(*), right(*)
      integer(c_size_t), value :: left_len, right_len, out_len
      integer(c_int), value :: n_left, n_right, n_cols, left_channel, &
          right_channel
      real(c_double) :: out(*)
    end function

    type(c_ptr) function c_gpr_prior_mean_constant(val) &
        bind(C, name='gpr_prior_mean_constant')
      import :: c_ptr, c_double
      real(c_double), value :: val
    end function

    type(c_ptr) function c_gpr_prior_mean_linear(slope, n_dims, intercept) &
        bind(C, name='gpr_prior_mean_linear')
      import :: c_ptr, c_int, c_double
      real(c_double), intent(in) :: slope(*)
      integer(c_int), value :: n_dims
      real(c_double), value :: intercept
    end function

    type(c_ptr) function c_gpr_prior_mean_rgpot(backend, scale) &
        bind(C, name='gpr_prior_mean_rgpot')
      import :: c_ptr, c_char, c_double
      character(kind=c_char), intent(in) :: backend(*)
      real(c_double), value :: scale
    end function

    type(c_ptr) function c_gpr_prior_mean_potential(pot, atoms, scale) &
        bind(C, name='gpr_prior_mean_potential')
      import :: c_ptr, c_double
      type(c_ptr), value :: pot, atoms
      real(c_double), value :: scale
    end function

    type(c_ptr) function c_gpr_prior_multifidelity(rho, low, delta) &
        bind(C, name='gpr_prior_multifidelity')
      import :: c_ptr, c_double
      real(c_double), value :: rho
      type(c_ptr), value :: low, delta
    end function

    type(c_ptr) function c_gpr_prior_with_kernel(prior, kernel) &
        bind(C, name='gpr_prior_with_kernel')
      import :: c_ptr
      type(c_ptr), value :: prior, kernel
    end function

    subroutine c_gpr_prior_destroy(prior) bind(C, name='gpr_prior_destroy')
      import :: c_ptr
      type(c_ptr), value :: prior
    end subroutine

    integer(c_int) function c_gpr_model_set_prior(model, prior) &
        bind(C, name='gpr_model_set_prior')
      import :: c_ptr, c_int
      type(c_ptr), value :: model, prior
    end function

    integer(c_int) function c_gpr_model_set_prior_merge(model, name) &
        bind(C, name='gpr_model_set_prior_merge')
      import :: c_ptr, c_int, c_char
      type(c_ptr), value :: model
      character(kind=c_char), intent(in) :: name(*)
    end function

    integer(c_int) function c_gpr_prior_mf_cov_checked(prior, left_fid, &
        right_fid, left, left_len, n_left, right, right_len, n_right, n_cols, &
        left_channel, right_channel, out, out_len) &
        bind(C, name='gpr_prior_multifidelity_covariance_checked')
      import :: c_ptr, c_int, c_size_t, c_double
      type(c_ptr), value :: prior
      integer(c_int), value :: left_fid, right_fid, n_left, n_right, n_cols, &
          left_channel, right_channel
      real(c_double), intent(in) :: left(*), right(*)
      integer(c_size_t), value :: left_len, right_len, out_len
      real(c_double) :: out(*)
    end function

    integer(c_int) function c_gpr_prior_merge_experts_checked(rule, means, &
        means_len, variances, variances_len, beta, beta_len, n, prior_mean, &
        prior_variance, mean_out, variance_out) &
        bind(C, name='gpr_prior_merge_experts_checked')
      import :: c_ptr, c_int, c_size_t, c_double
      integer(c_int), value :: rule, n
      real(c_double), intent(in) :: means(*), variances(*)
      type(c_ptr), value :: beta
      integer(c_size_t), value :: means_len, variances_len, beta_len
      real(c_double), value :: prior_mean, prior_variance
      real(c_double) :: mean_out, variance_out
    end function

    integer(c_int) function c_gpr_prior_learn_weights_checked(targets, &
        targets_len, expert_means, means_len, expert_variances, vars_len, &
        n_obs, n_experts, weights_out, weights_len) &
        bind(C, name='gpr_prior_learn_expert_weights_checked')
      import :: c_int, c_size_t, c_double
      real(c_double), intent(in) :: targets(*), expert_means(*), &
          expert_variances(*)
      integer(c_size_t), value :: targets_len, means_len, vars_len, weights_len
      integer(c_int), value :: n_obs, n_experts
      real(c_double) :: weights_out(*)
    end function

    type(c_ptr) function c_gpr_koh_create(low_kernel, discrepancy_kernel, &
        ard, learn_rho, learn_noise, rho, low_noise_var, high_noise_var) &
        bind(C, name='gpr_koh_create')
      import :: c_ptr, c_int, c_double
      integer(c_int), value :: low_kernel, discrepancy_kernel, ard, &
          learn_rho, learn_noise
      real(c_double), value :: rho, low_noise_var, high_noise_var
    end function

    subroutine c_gpr_koh_destroy(koh) bind(C, name='gpr_koh_destroy')
      import :: c_ptr
      type(c_ptr), value :: koh
    end subroutine

    integer(c_int) function c_gpr_koh_fit_checked(koh, X_low, X_low_len, &
        E_low, E_low_len, G_low, G_low_len, n_low, X_high, X_high_len, &
        E_high, E_high_len, G_high, G_high_len, n_high, n_dims, opt_hyper) &
        bind(C, name='gpr_koh_fit_checked')
      import :: c_ptr, c_int, c_size_t, c_double
      type(c_ptr), value :: koh, G_low, G_high
      real(c_double), intent(in) :: X_low(*), E_low(*), X_high(*), E_high(*)
      integer(c_size_t), value :: X_low_len, E_low_len, G_low_len, &
          X_high_len, E_high_len, G_high_len
      integer(c_int), value :: n_low, n_high, n_dims, opt_hyper
    end function

    integer(c_int) function c_gpr_koh_fit_surface_checked(koh, low_prior, &
        atoms, X_high, X_high_len, E_high, E_high_len, G_high, G_high_len, &
        n_high, n_dims, opt_hyper) bind(C, name='gpr_koh_fit_surface_checked')
      import :: c_ptr, c_int, c_size_t, c_double
      type(c_ptr), value :: koh, low_prior, atoms, G_high
      real(c_double), intent(in) :: X_high(*), E_high(*)
      integer(c_size_t), value :: X_high_len, E_high_len, G_high_len
      integer(c_int), value :: n_high, n_dims, opt_hyper
    end function

    integer(c_int) function c_gpr_koh_predict_checked(koh, X_queries, X_len, &
        n_queries, n_dims, E_mean_out, E_mean_len, E_var_out, E_var_len, &
        G_mean_out, G_mean_len, G_var_out, G_var_len) &
        bind(C, name='gpr_koh_predict_checked')
      import :: c_ptr, c_int, c_size_t, c_double
      type(c_ptr), value :: koh, G_mean_out, G_var_out
      real(c_double), intent(in) :: X_queries(*)
      integer(c_size_t), value :: X_len, E_mean_len, E_var_len, G_mean_len, &
          G_var_len
      integer(c_int), value :: n_queries, n_dims
      real(c_double) :: E_mean_out(*), E_var_out(*)
    end function

    integer(c_int) function c_gpr_koh_get_rho(koh, rho_out) &
        bind(C, name='gpr_koh_get_rho')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: koh
      real(c_double) :: rho_out
    end function

    type(c_ptr) function c_gpr_committee_create(rule, weights, weights_len, &
        n_weights) bind(C, name='gpr_committee_create')
      import :: c_ptr, c_int, c_size_t
      integer(c_int), value :: rule, n_weights
      type(c_ptr), value :: weights
      integer(c_size_t), value :: weights_len
    end function

    subroutine c_gpr_committee_destroy(committee) &
        bind(C, name='gpr_committee_destroy')
      import :: c_ptr
      type(c_ptr), value :: committee
    end subroutine

    integer(c_int) function c_gpr_committee_add_model(committee, model) &
        bind(C, name='gpr_committee_add_model')
      import :: c_ptr, c_int
      type(c_ptr), value :: committee, model
    end function

    integer(c_int) function c_gpr_committee_predict_checked(committee, &
        R_query, R_len, n_dims, E_out, E_var_out, G_out, G_len, G_var_out, &
        G_var_len) bind(C, name='gpr_committee_predict_checked')
      import :: c_ptr, c_int, c_size_t, c_double
      type(c_ptr), value :: committee
      real(c_double), intent(in) :: R_query(*)
      integer(c_size_t), value :: R_len, G_len, G_var_len
      integer(c_int), value :: n_dims
      real(c_double) :: E_out, E_var_out, G_out(*), G_var_out(*)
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
    procedure :: set_rff_features => gpmodel_set_rff_features
    procedure :: get_rff_selection => gpmodel_get_rff_selection
    procedure :: predict_energy_variance_interval => &
        gpmodel_predict_energy_variance_interval
    procedure :: noise_floor_report => gpmodel_noise_floor_report
    procedure :: set_prior => gpmodel_set_prior
    procedure :: set_prior_merge => gpmodel_set_prior_merge
    procedure :: model_type => gpmodel_model_type
    procedure :: n_lengthscales => gpmodel_n_lengthscales
    procedure :: get_lengthscales => gpmodel_get_lengthscales
    procedure :: set_lengthscales => gpmodel_set_lengthscales
    procedure :: get_magn_sigma2 => gpmodel_get_magn_sigma2
    procedure :: set_magn_sigma2 => gpmodel_set_magn_sigma2
    procedure :: get_sigma2 => gpmodel_get_sigma2
    procedure :: set_sigma2 => gpmodel_set_sigma2
    procedure :: get_jitter => gpmodel_get_jitter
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
  ! Kernel, prior, co-kriging and committee handles (ABI 1.15)
  ! =====================================================================

  !> Composable energy-gradient kernel (wraps opaque gpr_kernel_t)
  type, public :: KernelHandle
    private
    type(c_ptr) :: handle = c_null_ptr
    integer, pointer :: references => null()
  contains
    procedure :: covariance => kernel_covariance
    procedure :: is_valid => kernel_is_valid
    procedure :: get_handle => kernel_get_handle
    procedure :: release => kernel_release
    procedure, private :: assign => kernel_assign
    generic, public :: assignment(=) => assign
    final     :: kernel_finalize
  end type

  !> Prior description (wraps opaque gpr_prior_t)
  type, public :: PriorHandle
    private
    type(c_ptr) :: handle = c_null_ptr
    integer, pointer :: references => null()
  contains
    procedure :: multifidelity_covariance => prior_multifidelity_covariance
    procedure :: is_valid => prior_is_valid
    procedure :: get_handle => prior_get_handle
    procedure :: release => prior_release
    procedure, private :: assign => prior_assign
    generic, public :: assignment(=) => assign
    final     :: prior_finalize
  end type

  !> Two-level Kennedy-O'Hagan co-kriging model (wraps opaque gpr_koh_t)
  type, public :: KOHModel
    private
    type(c_ptr) :: handle = c_null_ptr
    integer, pointer :: references => null()
  contains
    procedure :: fit => koh_fit
    procedure :: fit_surface => koh_fit_surface
    procedure :: predict => koh_predict
    procedure :: get_rho => koh_get_rho
    procedure :: is_valid => koh_is_valid
    procedure :: get_handle => koh_get_handle
    procedure :: release => koh_release
    procedure, private :: assign => koh_assign
    generic, public :: assignment(=) => assign
    final     :: koh_finalize
  end type

  !> Committee of trained models merged by a rule (wraps opaque gpr_committee_t)
  type, public :: ExpertCommittee
    private
    type(c_ptr) :: handle = c_null_ptr
    integer, pointer :: references => null()
  contains
    procedure :: add_model => committee_add_model
    procedure :: predict => committee_predict
    procedure :: is_valid => committee_is_valid
    procedure :: get_handle => committee_get_handle
    procedure :: release => committee_release
    procedure, private :: assign => committee_assign
    generic, public :: assignment(=) => assign
    final     :: committee_finalize
  end type

  ! =====================================================================
  ! Public module procedures
  ! =====================================================================

  public :: gpr_lj_energy
  public :: gpr_muller_brown_energy
  public :: gpr_leps_energy
  public :: gpr_oracle_lj, gpr_oracle_muller_brown, gpr_oracle_leps

  ! Version, ABI and errors
  public :: gpr_version_string, gpr_error_message, gpr_last_error_message
  public :: gpr_last_error
  public :: gpr_check_abi
  public :: gpr_version_components, gpr_abi_version
  public :: gpr_status_name, gpr_last_status, gpr_prior_evaluations

  ! Build and runtime introspection
  public :: gpr_backend_name, gpr_backend_requires_mpi
  public :: gpr_mpi_initialized, gpr_mpi_world_rank, gpr_mpi_world_size
  public :: gpr_omp_max_threads

  ! Runtime configuration and train-phase timers
  public :: gpr_set_linalg_mode, gpr_linalg_mode
  public :: gpr_set_linalg_threads, gpr_set_library_serial
  public :: gpr_set_training_product, gpr_training_product_configured
  public :: gpr_check_model_package
  public :: gpr_train_phase_reset, gpr_train_phase_read
  public :: gpr_train_phase_read_leaves

  ! Potential wrappers
  public :: gpr_potential_from_force, gpr_potential_from_force_with_uncertainty

  ! Searches
  public :: gpr_neb_search, gpr_dimer_search, gpr_minimize
  public :: gpr_dimer_search_potential, gpr_dimer_search_raw
  public :: gpr_neb_search_potential
  public :: gpr_neb_search_local, gpr_neb_search_local_potential
  public :: gpr_neb_search_periodic, gpr_neb_search_periodic_potential
  public :: gpr_neb_request_index_certificate, gpr_neb_request_sidpp
  public :: gpr_neb_search_gp, gpr_neb_search_gp_potential, gpr_ocineb_search
  public :: gpr_atoms_config_defaults, gpr_atoms_simple
  public :: gpr_dimer_config_defaults, gpr_model_config_defaults
  public :: gpr_neb_config_defaults, gpr_minimize_config_defaults
  public :: gpr_ocineb_config_defaults, gpr_local_band_config_defaults
  public :: gpr_periodic_band_config_defaults

  ! Kernel and prior algebra, co-kriging and committees
  public :: gpr_kernel_squared_exponential, gpr_kernel_matern52
  public :: gpr_kernel_constant, gpr_kernel_linear
  public :: gpr_kernel_sum, gpr_kernel_product, gpr_kernel_scale
  public :: gpr_kernel_active_dims, gpr_kernel_species_active_dims
  public :: gpr_kernel_warp, gpr_kernel_change_of_variables
  public :: gpr_kernel_inverse_distance, gpr_kernel_invariant_swap
  public :: gpr_kernel_periodize
  public :: gpr_prior_mean_constant, gpr_prior_mean_linear
  public :: gpr_prior_mean_rgpot, gpr_prior_mean_potential
  public :: gpr_prior_multifidelity, gpr_prior_with_kernel
  public :: gpr_prior_merge_experts, gpr_prior_learn_expert_weights
  public :: gpr_koh_create, gpr_committee_create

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

    if (n_coords <= 0 .or. size(R_query) < n_coords .or. &
        size(H_out, kind=c_size_t) < &
        int(n_coords, c_size_t) * int(n_coords, c_size_t)) then
      rc = GPR_ERR_INVALID_ARG
    else
      rc = c_gpr_model_predict_hessian(self%handle, R_query, H_out, &
          int(n_coords, c_int))
    end if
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
      if (rc == GPR_SUCCESS) order = int(c_order)
    end if
    call report_status(rc, ierr)
  end subroutine

  !> Optimizer iterations the last train ran, or -1 if missing. With rgmin the
  !> count is the SCG steps plus the L-BFGS fallback steps; with the builtin SCG
  !> it is the SCG steps only.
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

  !> Why the last train stopped ("tolerances", "gradient", "budget", ...).
  function gpmodel_fit_stop_reason(self) result(reason)
    class(GPModel), intent(in) :: self
    character(len=:), allocatable :: reason
    reason = from_c_string(c_gpr_model_fit_stop_reason(self%handle))
  end function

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
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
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
    ud = c_null_ptr
    if (present(user_data)) ud = user_data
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

    if (n_atoms <= 0 .or. size(R) < 3 * n_atoms .or. &
        size(F) < 3 * n_atoms .or. size(atomic_nrs) < n_atoms) then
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

    if (n_atoms <= 0 .or. size(R) < 3 * n_atoms .or. &
        size(F) < 3 * n_atoms .or. size(atomic_nrs) < n_atoms) then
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
  ! Kernel, prior, co-kriging and committee handles
  ! ===================================================================

  !> Take the first reference to a handle a constructor returned, or report
  !> the status of the constructor that returned none.
  subroutine adopt_handle(handle, references, stat, errmsg)
    type(c_ptr), intent(in) :: handle
    integer, pointer, intent(inout) :: references
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg

    if (c_associated(handle)) then
      allocate(references, source=1)
      call report_status(GPR_SUCCESS, stat, errmsg)
    else
      call report_status(failed_status(), stat, errmsg)
    end if
  end subroutine

  !> Squared-exponential kernel; one length scale is isotropic, size(lengths)
  !> fixes the input dimension otherwise.
  function gpr_kernel_squared_exponential(lengths, variance, &
      stat, errmsg) result(self)
    real(c_double), intent(in) :: lengths(:)
    real(c_double), intent(in) :: variance
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(KernelHandle) :: self

    self%handle = c_gpr_kernel_squared_exponential(lengths, &
        int(size(lengths), c_int), variance)
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Matern 5/2 kernel of the scaled radius.
  function gpr_kernel_matern52(lengths, variance, stat, errmsg) result(self)
    real(c_double), intent(in) :: lengths(:)
    real(c_double), intent(in) :: variance
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(KernelHandle) :: self

    self%handle = c_gpr_kernel_matern52(lengths, int(size(lengths), c_int), &
        variance)
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Constant kernel; dimension defaults to any (-1).
  function gpr_kernel_constant(variance, dimension, stat, errmsg) result(self)
    real(c_double), intent(in) :: variance
    integer, intent(in), optional :: dimension
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(KernelHandle) :: self

    self%handle = c_gpr_kernel_constant(variance, &
        int(optional_int(dimension, -1), c_int))
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Linear kernel sum_d v_d (x_d - c_d)(y_d - c_d); offset defaults to zero.
  function gpr_kernel_linear(variances, offset, stat, errmsg) result(self)
    real(c_double), intent(in) :: variances(:)
    real(c_double), intent(in), optional, target :: offset(:)
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(KernelHandle) :: self
    real(c_double), allocatable, target :: copy(:)
    type(c_ptr) :: poff

    poff = c_null_ptr
    if (present(offset)) then
      if (size(offset) /= size(variances)) then
        call report_status(GPR_ERR_INVALID_ARG, stat, errmsg, &
            'linear kernel offset and variances differ in length')
        return
      end if
      copy = offset
      poff = c_loc(copy)
    end if
    self%handle = c_gpr_kernel_linear(variances, poff, &
        int(size(variances), c_int))
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Sum of two kernels; the result shares both.
  function gpr_kernel_sum(left, right, stat, errmsg) result(self)
    type(KernelHandle), intent(in) :: left, right
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(KernelHandle) :: self

    self%handle = c_gpr_kernel_sum(left%handle, right%handle)
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Pointwise product of two kernels; the result shares both.
  function gpr_kernel_product(left, right, stat, errmsg) result(self)
    type(KernelHandle), intent(in) :: left, right
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(KernelHandle) :: self

    self%handle = c_gpr_kernel_product(left%handle, right%handle)
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> scale times kernel.
  function gpr_kernel_scale(scale, kernel, stat, errmsg) result(self)
    real(c_double), intent(in) :: scale
    type(KernelHandle), intent(in) :: kernel
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(KernelHandle) :: self

    self%handle = c_gpr_kernel_scale(scale, kernel%handle)
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> kernel on the zero-based coordinates dims, as in the C API.
  function gpr_kernel_active_dims(kernel, dims, ambient_dim, &
      stat, errmsg) result(self)
    type(KernelHandle), intent(in) :: kernel
    integer, intent(in) :: dims(:)
    integer, intent(in), optional :: ambient_dim
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(KernelHandle) :: self

    self%handle = c_gpr_kernel_active_dims(kernel%handle, int(dims, c_int), &
        int(size(dims), c_int), int(optional_int(ambient_dim, -1), c_int))
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> kernel on the moving Cartesian coordinates of one element.
  function gpr_kernel_species_active_dims(kernel, atoms, atomic_number, &
      stat, errmsg) result(self)
    type(KernelHandle), intent(in) :: kernel
    type(AtomsConfig), intent(in) :: atoms
    integer, intent(in) :: atomic_number
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(KernelHandle) :: self

    self%handle = c_gpr_kernel_species_active_dims(kernel%handle, &
        atoms%handle, int(atomic_number, c_int))
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> kernel of the componentwise warp w(x_d). warp and user_data must stay
  !> valid while the kernel is used.
  function gpr_kernel_warp(kernel, warp, user_data, stat, errmsg) result(self)
    type(KernelHandle), intent(in) :: kernel
    procedure(gpr_warp_interface) :: warp
    type(c_ptr), intent(in), optional :: user_data
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(KernelHandle) :: self

    self%handle = c_gpr_kernel_warp(kernel%handle, c_funloc(warp), &
        optional_ptr(user_data))
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Pullback of kernel along the feature map. feature and user_data must
  !> stay valid while the kernel is used.
  function gpr_kernel_change_of_variables(kernel, n_in, n_feat, feature, &
      user_data, stat, errmsg) result(self)
    type(KernelHandle), intent(in) :: kernel
    integer, intent(in) :: n_in, n_feat
    procedure(gpr_feature_interface) :: feature
    type(c_ptr), intent(in), optional :: user_data
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(KernelHandle) :: self

    self%handle = c_gpr_kernel_change_of_variables(kernel%handle, &
        int(n_in, c_int), int(n_feat, c_int), c_funloc(feature), &
        optional_ptr(user_data))
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Pullback of kernel along the inverse interatomic distances.
  function gpr_kernel_inverse_distance(kernel, atoms, stat, errmsg) result(self)
    type(KernelHandle), intent(in) :: kernel
    type(AtomsConfig), intent(in) :: atoms
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(KernelHandle) :: self

    self%handle = c_gpr_kernel_inverse_distance(kernel%handle, atoms%handle)
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Reynolds average over the swap of the zero-based coordinates i and j.
  function gpr_kernel_invariant_swap(kernel, i, j, dimension, &
      stat, errmsg) result(self)
    type(KernelHandle), intent(in) :: kernel
    integer, intent(in) :: i, j, dimension
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(KernelHandle) :: self

    self%handle = c_gpr_kernel_invariant_swap(kernel%handle, int(i, c_int), &
        int(j, c_int), int(dimension, c_int))
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Symmetric image sum over n_shifts shift vectors, stored row-major in
  !> shifts (n_shifts * dimension values).
  function gpr_kernel_periodize(kernel, shifts, n_shifts, dimension, &
      stat, errmsg) result(self)
    type(KernelHandle), intent(in) :: kernel
    real(c_double), intent(in) :: shifts(:)
    integer, intent(in) :: n_shifts, dimension
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(KernelHandle) :: self

    self%handle = c_gpr_kernel_periodize(kernel%handle, shifts, &
        size(shifts, kind=c_size_t), int(n_shifts, c_int), &
        int(dimension, c_int))
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Covariance block between channels of n_left and n_right points, each a
  !> row of n_cols values in the flat row-major left and right. out receives
  !> the row-major n_left by n_right block. Channel -1 is the energy and d
  !> the gradient coordinate d.
  subroutine kernel_covariance(self, left, n_left, right, n_right, n_cols, &
      left_channel, right_channel, out, ierr)
    class(KernelHandle), intent(in) :: self
    real(c_double), intent(in) :: left(:), right(:)
    integer, intent(in) :: n_left, n_right, n_cols, left_channel, &
        right_channel
    real(c_double), intent(inout) :: out(:)
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_kernel_covariance_checked(self%handle, left, &
        size(left, kind=c_size_t), int(n_left, c_int), right, &
        size(right, kind=c_size_t), int(n_right, c_int), int(n_cols, c_int), &
        int(left_channel, c_int), int(right_channel, c_int), out, &
        size(out, kind=c_size_t))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Prior with a constant mean in energy units.
  function gpr_prior_mean_constant(value, stat, errmsg) result(self)
    real(c_double), intent(in) :: value
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(PriorHandle) :: self

    self%handle = c_gpr_prior_mean_constant(value)
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Prior with the affine mean slope . x + intercept.
  function gpr_prior_mean_linear(slope, intercept, stat, errmsg) result(self)
    real(c_double), intent(in) :: slope(:)
    real(c_double), intent(in) :: intercept
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(PriorHandle) :: self

    self%handle = c_gpr_prior_mean_linear(slope, int(size(slope), c_int), &
        intercept)
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Prior mean scale * E of a named rgpot backend.
  function gpr_prior_mean_rgpot(backend, scale, stat, errmsg) result(self)
    character(len=*), intent(in) :: backend
    real(c_double), intent(in) :: scale
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(PriorHandle) :: self

    self%handle = c_gpr_prior_mean_rgpot(to_c_string(backend), scale)
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Prior mean scale * E of a potential; the prior shares pot.
  function gpr_prior_mean_potential(pot, atoms, scale, &
      stat, errmsg) result(self)
    type(PotentialHandle), intent(in) :: pot
    type(AtomsConfig), intent(in) :: atoms
    real(c_double), intent(in) :: scale
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(PriorHandle) :: self

    self%handle = c_gpr_prior_mean_potential(pot%handle, atoms%handle, &
        scale)
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Kennedy-O'Hagan description f_high = rho f_low + delta.
  function gpr_prior_multifidelity(rho, low, delta, stat, errmsg) result(self)
    real(c_double), intent(in) :: rho
    type(KernelHandle), intent(in) :: low, delta
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(PriorHandle) :: self

    self%handle = c_gpr_prior_multifidelity(rho, low%handle, delta%handle)
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> prior plus a kernel summand, added to any kernel prior carries.
  function gpr_prior_with_kernel(prior, kernel, stat, errmsg) result(self)
    type(PriorHandle), intent(in) :: prior
    type(KernelHandle), intent(in) :: kernel
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(PriorHandle) :: self

    self%handle = c_gpr_prior_with_kernel(prior%handle, kernel%handle)
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Covariance block of a multi-fidelity prior between levels 0 (low) and
  !> 1 (high); the arrays are as for KernelHandle%covariance.
  subroutine prior_multifidelity_covariance(self, left_fidelity, &
      right_fidelity, left, n_left, right, n_right, n_cols, left_channel, &
      right_channel, out, ierr)
    class(PriorHandle), intent(in) :: self
    integer, intent(in) :: left_fidelity, right_fidelity
    real(c_double), intent(in) :: left(:), right(:)
    integer, intent(in) :: n_left, n_right, n_cols, left_channel, &
        right_channel
    real(c_double), intent(inout) :: out(:)
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_prior_mf_cov_checked(self%handle, int(left_fidelity, c_int), &
        int(right_fidelity, c_int), left, size(left, kind=c_size_t), &
        int(n_left, c_int), right, size(right, kind=c_size_t), &
        int(n_right, c_int), int(n_cols, c_int), int(left_channel, c_int), &
        int(right_channel, c_int), out, size(out, kind=c_size_t))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Replace the prior of an initialized model. Takes effect at the next
  !> train.
  subroutine gpmodel_set_prior(self, prior, ierr)
    class(GPModel), intent(inout) :: self
    type(PriorHandle), intent(in) :: prior
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_set_prior(self%handle, prior%handle)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Apply a CLI prior merge name such as "off" or "physics-lj".
  subroutine gpmodel_set_prior_merge(self, name, ierr)
    class(GPModel), intent(inout) :: self
    character(len=*), intent(in) :: name
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_set_prior_merge(self%handle, to_c_string(name))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Merge Gaussian expert predictions by rule (GPR_EXPERT_*). beta holds
  !> the expert weights; without it the rule default applies.
  subroutine gpr_prior_merge_experts(rule, means, variances, prior_mean, &
      prior_variance, mean_out, variance_out, beta, ierr)
    integer, intent(in) :: rule
    real(c_double), intent(in) :: means(:), variances(:)
    real(c_double), intent(in) :: prior_mean, prior_variance
    real(c_double), intent(out) :: mean_out, variance_out
    real(c_double), intent(in), optional, target :: beta(:)
    integer, intent(out), optional :: ierr
    real(c_double), allocatable, target :: weights(:)
    type(c_ptr) :: pbeta
    integer(c_size_t) :: nbeta
    integer(c_int) :: rc

    pbeta = c_null_ptr
    nbeta = 0_c_size_t
    if (present(beta)) then
      weights = beta
      pbeta = c_loc(weights)
      nbeta = size(weights, kind=c_size_t)
    end if
    rc = c_gpr_prior_merge_experts_checked(int(rule, c_int), means, &
        size(means, kind=c_size_t), variances, size(variances, kind=c_size_t), &
        pbeta, nbeta, int(size(means), c_int), prior_mean, prior_variance, &
        mean_out, variance_out)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Simplex expert weights from calibration targets. expert_means and
  !> expert_variances are row-major n_obs by n_experts.
  subroutine gpr_prior_learn_expert_weights(targets, expert_means, &
      expert_variances, n_obs, n_experts, weights_out, ierr)
    real(c_double), intent(in) :: targets(:), expert_means(:), &
        expert_variances(:)
    integer, intent(in) :: n_obs, n_experts
    real(c_double), intent(inout) :: weights_out(:)
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_prior_learn_weights_checked(targets, &
        size(targets, kind=c_size_t), expert_means, &
        size(expert_means, kind=c_size_t), expert_variances, &
        size(expert_variances, kind=c_size_t), int(n_obs, c_int), &
        int(n_experts, c_int), weights_out, size(weights_out, kind=c_size_t))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Two-level Kennedy-O'Hagan model with GPR_KOH_KERNEL_* families. The MAP
  !> objective regularizes the kernel variances and length scales only.
  function gpr_koh_create(low_kernel, discrepancy_kernel, ard, learn_rho, &
      learn_noise, rho, low_noise_var, high_noise_var, stat, errmsg) &
      result(self)
    integer, intent(in) :: low_kernel, discrepancy_kernel
    logical, intent(in) :: ard, learn_rho, learn_noise
    real(c_double), intent(in) :: rho, low_noise_var, high_noise_var
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(KOHModel) :: self

    self%handle = c_gpr_koh_create(int(low_kernel, c_int), &
        int(discrepancy_kernel, c_int), c_flag(ard), c_flag(learn_rho), &
        c_flag(learn_noise), rho, low_noise_var, high_noise_var)
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Fit on row-major n by n_dims inputs X and energies E of both levels,
  !> with gradients G_low and G_high (both or neither).
  subroutine koh_fit(self, X_low, E_low, n_low, X_high, E_high, n_high, &
      n_dims, optimize, ierr, G_low, G_high)
    class(KOHModel), intent(inout) :: self
    real(c_double), intent(in) :: X_low(:), E_low(:), X_high(:), E_high(:)
    integer, intent(in) :: n_low, n_high, n_dims
    logical, intent(in) :: optimize
    integer, intent(out), optional :: ierr
    real(c_double), intent(in), optional, target :: G_low(:), G_high(:)
    real(c_double), allocatable, target :: gl(:), gh(:)
    type(c_ptr) :: pgl, pgh
    integer(c_size_t) :: ngl, ngh
    integer(c_int) :: rc

    pgl = c_null_ptr
    pgh = c_null_ptr
    ngl = 0_c_size_t
    ngh = 0_c_size_t
    if (present(G_low)) then
      gl = G_low
      pgl = c_loc(gl)
      ngl = size(gl, kind=c_size_t)
    end if
    if (present(G_high)) then
      gh = G_high
      pgh = c_loc(gh)
      ngh = size(gh, kind=c_size_t)
    end if
    rc = c_gpr_koh_fit_checked(self%handle, X_low, size(X_low, kind=c_size_t), &
        E_low, size(E_low, kind=c_size_t), pgl, ngl, int(n_low, c_int), &
        X_high, size(X_high, kind=c_size_t), E_high, &
        size(E_high, kind=c_size_t), pgh, ngh, int(n_high, c_int), &
        int(n_dims, c_int), c_flag(optimize))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Fit the high level over the surface mean of low_prior, with gradients
  !> when G_high is present. atoms is needed for an rgpot prior only.
  subroutine koh_fit_surface(self, low_prior, X_high, E_high, n_high, &
      n_dims, optimize, ierr, atoms, G_high)
    class(KOHModel), intent(inout) :: self
    type(PriorHandle), intent(in) :: low_prior
    real(c_double), intent(in) :: X_high(:), E_high(:)
    integer, intent(in) :: n_high, n_dims
    logical, intent(in) :: optimize
    integer, intent(out), optional :: ierr
    type(AtomsConfig), intent(in), optional :: atoms
    real(c_double), intent(in), optional, target :: G_high(:)
    real(c_double), allocatable, target :: gh(:)
    type(c_ptr) :: patoms, pgh
    integer(c_size_t) :: ngh
    integer(c_int) :: rc

    patoms = c_null_ptr
    if (present(atoms)) patoms = atoms%handle
    pgh = c_null_ptr
    ngh = 0_c_size_t
    if (present(G_high)) then
      gh = G_high
      pgh = c_loc(gh)
      ngh = size(gh, kind=c_size_t)
    end if
    rc = c_gpr_koh_fit_surface_checked(self%handle, low_prior%handle, &
        patoms, X_high, size(X_high, kind=c_size_t), E_high, &
        size(E_high, kind=c_size_t), pgh, ngh, int(n_high, c_int), &
        int(n_dims, c_int), c_flag(optimize))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> High-fidelity posterior at n_queries row-major points, with gradient
  !> means and variances when G_mean and G_var are present.
  subroutine koh_predict(self, X_queries, n_queries, n_dims, E_mean, E_var, &
      ierr, G_mean, G_var)
    class(KOHModel), intent(in) :: self
    real(c_double), intent(in) :: X_queries(:)
    integer, intent(in) :: n_queries, n_dims
    real(c_double), intent(inout) :: E_mean(:), E_var(:)
    integer, intent(out), optional :: ierr
    real(c_double), intent(inout), optional, target, contiguous :: G_mean(:), &
        G_var(:)
    type(c_ptr) :: pgm, pgv
    integer(c_size_t) :: ngm, ngv
    integer(c_int) :: rc

    pgm = c_null_ptr
    pgv = c_null_ptr
    ngm = 0_c_size_t
    ngv = 0_c_size_t
    if (present(G_mean)) then
      pgm = c_loc(G_mean)
      ngm = size(G_mean, kind=c_size_t)
    end if
    if (present(G_var)) then
      pgv = c_loc(G_var)
      ngv = size(G_var, kind=c_size_t)
    end if
    rc = c_gpr_koh_predict_checked(self%handle, X_queries, &
        size(X_queries, kind=c_size_t), int(n_queries, c_int), &
        int(n_dims, c_int), E_mean, size(E_mean, kind=c_size_t), E_var, &
        size(E_var, kind=c_size_t), pgm, ngm, pgv, ngv)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Current scale rho between the levels.
  subroutine koh_get_rho(self, rho, ierr)
    class(KOHModel), intent(in) :: self
    real(c_double), intent(out) :: rho
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_koh_get_rho(self%handle, rho)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Committee merging trained models by rule (GPR_EXPERT_*), with optional
  !> expert weights.
  function gpr_committee_create(rule, weights, stat, errmsg) result(self)
    integer, intent(in) :: rule
    real(c_double), intent(in), optional, target :: weights(:)
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    type(ExpertCommittee) :: self
    real(c_double), allocatable, target :: copy(:)
    type(c_ptr) :: pw
    integer(c_size_t) :: nw

    pw = c_null_ptr
    nw = 0_c_size_t
    if (present(weights)) then
      copy = weights
      pw = c_loc(copy)
      nw = size(copy, kind=c_size_t)
    end if
    self%handle = c_gpr_committee_create(int(rule, c_int), pw, nw, &
        int(nw, c_int))
    call adopt_handle(self%handle, self%references, stat, errmsg)
  end function

  !> Add a trained model; the committee shares it.
  subroutine committee_add_model(self, model, ierr)
    class(ExpertCommittee), intent(inout) :: self
    type(GPModel), intent(in) :: model
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_committee_add_model(self%handle, model%handle)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Merged energy, gradient and variances at one configuration of n_dims
  !> coordinates. Each gradient component is merged as its own Gaussian.
  subroutine committee_predict(self, R_query, n_dims, E, E_var, G, G_var, &
      ierr)
    class(ExpertCommittee), intent(in) :: self
    real(c_double), intent(in) :: R_query(:)
    integer, intent(in) :: n_dims
    real(c_double), intent(out) :: E, E_var
    real(c_double), intent(inout) :: G(:), G_var(:)
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_committee_predict_checked(self%handle, R_query, &
        size(R_query, kind=c_size_t), int(n_dims, c_int), E, E_var, G, &
        size(G, kind=c_size_t), G_var, size(G_var, kind=c_size_t))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  integer function optional_int(value, default)
    integer, intent(in), optional :: value
    integer, intent(in) :: default
    optional_int = default
    if (present(value)) optional_int = value
  end function

  type(c_ptr) function optional_ptr(value)
    type(c_ptr), intent(in), optional :: value
    optional_ptr = c_null_ptr
    if (present(value)) optional_ptr = value
  end function

  integer(c_int) function c_flag(value)
    logical, intent(in) :: value
    c_flag = 0_c_int
    if (value) c_flag = 1_c_int
  end function

  logical function kernel_is_valid(self)
    class(KernelHandle), intent(in) :: self
    kernel_is_valid = c_associated(self%handle)
  end function

  type(c_ptr) function kernel_get_handle(self)
    class(KernelHandle), intent(in) :: self
    kernel_get_handle = self%handle
  end function

  impure elemental subroutine kernel_assign(self, other)
    class(KernelHandle), intent(inout) :: self
    type(KernelHandle), intent(in) :: other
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

  subroutine kernel_release(self)
    class(KernelHandle), intent(inout) :: self
    if (associated(self%references)) then
      self%references = self%references - 1
      if (self%references == 0) then
        call c_gpr_kernel_destroy(self%handle)
        deallocate(self%references)
      end if
    end if
    self%handle = c_null_ptr
    nullify(self%references)
  end subroutine

  impure elemental subroutine kernel_finalize(self)
    type(KernelHandle), intent(inout) :: self
    call self%release()
  end subroutine

  logical function prior_is_valid(self)
    class(PriorHandle), intent(in) :: self
    prior_is_valid = c_associated(self%handle)
  end function

  type(c_ptr) function prior_get_handle(self)
    class(PriorHandle), intent(in) :: self
    prior_get_handle = self%handle
  end function

  impure elemental subroutine prior_assign(self, other)
    class(PriorHandle), intent(inout) :: self
    type(PriorHandle), intent(in) :: other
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

  subroutine prior_release(self)
    class(PriorHandle), intent(inout) :: self
    if (associated(self%references)) then
      self%references = self%references - 1
      if (self%references == 0) then
        call c_gpr_prior_destroy(self%handle)
        deallocate(self%references)
      end if
    end if
    self%handle = c_null_ptr
    nullify(self%references)
  end subroutine

  impure elemental subroutine prior_finalize(self)
    type(PriorHandle), intent(inout) :: self
    call self%release()
  end subroutine

  logical function koh_is_valid(self)
    class(KOHModel), intent(in) :: self
    koh_is_valid = c_associated(self%handle)
  end function

  type(c_ptr) function koh_get_handle(self)
    class(KOHModel), intent(in) :: self
    koh_get_handle = self%handle
  end function

  impure elemental subroutine koh_assign(self, other)
    class(KOHModel), intent(inout) :: self
    type(KOHModel), intent(in) :: other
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

  subroutine koh_release(self)
    class(KOHModel), intent(inout) :: self
    if (associated(self%references)) then
      self%references = self%references - 1
      if (self%references == 0) then
        call c_gpr_koh_destroy(self%handle)
        deallocate(self%references)
      end if
    end if
    self%handle = c_null_ptr
    nullify(self%references)
  end subroutine

  impure elemental subroutine koh_finalize(self)
    type(KOHModel), intent(inout) :: self
    call self%release()
  end subroutine

  logical function committee_is_valid(self)
    class(ExpertCommittee), intent(in) :: self
    committee_is_valid = c_associated(self%handle)
  end function

  type(c_ptr) function committee_get_handle(self)
    class(ExpertCommittee), intent(in) :: self
    committee_get_handle = self%handle
  end function

  impure elemental subroutine committee_assign(self, other)
    class(ExpertCommittee), intent(inout) :: self
    type(ExpertCommittee), intent(in) :: other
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

  subroutine committee_release(self)
    class(ExpertCommittee), intent(inout) :: self
    if (associated(self%references)) then
      self%references = self%references - 1
      if (self%references == 0) then
        call c_gpr_committee_destroy(self%handle)
        deallocate(self%references)
      end if
    end if
    self%handle = c_null_ptr
    nullify(self%references)
  end subroutine

  impure elemental subroutine committee_finalize(self)
    type(ExpertCommittee), intent(inout) :: self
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

  !> Prior-surface evaluations, separate from target-oracle evaluations.
  function gpr_prior_evaluations() result(count)
    integer(c_long) :: count
    count = c_gpr_prior_evaluations()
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

  !> Alias of gpr_last_error_message matching gpr_last_error in gpr_optim_c.h.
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

  !> "reproducible" (the default) or "library"; see gpr_set_linalg_mode in
  !> gpr_optim_c.h.
  subroutine gpr_set_linalg_mode(mode, stat, errmsg)
    character(len=*), intent(in) :: mode
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    call report_status(c_gpr_set_linalg_mode(to_c_string(mode)), stat, errmsg)
  end subroutine

  function gpr_linalg_mode() result(mode)
    character(len=:), allocatable :: mode
    mode = from_c_string(c_gpr_linalg_mode())
  end function

  subroutine gpr_set_linalg_threads(threads, stat, errmsg)
    integer, intent(in) :: threads
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    call report_status(c_gpr_set_linalg_threads(int(threads, c_int)), &
        stat, errmsg)
  end subroutine

  !> Select Eigen's serial factor/solve (true) or OpenMP panel kernels (false).
  subroutine gpr_set_library_serial(enabled, stat, errmsg)
    logical, intent(in) :: enabled
    integer, intent(out), optional :: stat
    character(len=*), intent(inout), optional :: errmsg
    integer(c_int) :: flag
    flag = 0_c_int
    if (enabled) flag = 1_c_int
    call report_status(c_gpr_set_library_serial(flag), stat, errmsg)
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
      R_saddle, E_saddle, report, stat, errmsg, orient_out, user_data)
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
    rc = c_gpr_dimer_search_report(pot, atoms%get_handle(), R_init, &
        orient_init, config, c_null_ptr, c_null_ptr, c_null_ptr, 0_c_int, &
        R_saddle, E_saddle, orient, report)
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

  !> GP-accelerated minimization from R_init. R_final, E_final and G_final
  !> are an oracle evaluation; converged is true when its gradient norm is
  !> below conv_tol. The first failed oracle evaluation ends the run with
  !> GPR_ERR_ORACLE.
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

end module gpr_optim
