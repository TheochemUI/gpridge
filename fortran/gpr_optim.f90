! SPDX-License-Identifier: MIT
! Copyright (c) 2022 Theochem @ Haskoli Islands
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

  ! How a NEB converged (gpr_neb_status_t)
  integer(c_int), parameter, public :: GPR_NEB_NOT_CONVERGED     = 0
  integer(c_int), parameter, public :: GPR_NEB_FORCE_TOLERANCE   = 1
  integer(c_int), parameter, public :: GPR_NEB_MODEL_NOISE_FLOOR = 2

  ! =====================================================================
  ! Enum values
  ! =====================================================================
  ! Model types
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

  ! =====================================================================
  ! C API bindings (private)
  ! =====================================================================
  interface
    ! Version
    type(c_ptr) function c_gpr_version() bind(C, name='gpr_version')
      import :: c_ptr
    end function

    function c_gpr_last_error() bind(C, name='gpr_last_error') result(p)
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

    integer(c_int) function c_gpr_model_train(model, R, E, G, n_obs, n_coords) &
        bind(C, name='gpr_model_train')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R(*)
      real(c_double), intent(in) :: E(*)
      real(c_double), intent(in) :: G(*)
      integer(c_int), value :: n_obs, n_coords
    end function

    integer(c_int) function c_gpr_model_update(model, R, E, G, n_new, n_coords) &
        bind(C, name='gpr_model_update')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R(*)
      real(c_double), intent(in) :: E(*)
      real(c_double), intent(in) :: G(*)
      integer(c_int), value :: n_new, n_coords
    end function

    integer(c_int) function c_gpr_model_predict(model, R_q, E, G, n_coords) &
        bind(C, name='gpr_model_predict')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      real(c_double), intent(out) :: E
      real(c_double), intent(out) :: G(*)
      integer(c_int), value :: n_coords
    end function

    integer(c_int) function c_gpr_model_predict_variance(model, R_q, vE, vG, n_coords) &
        bind(C, name='gpr_model_predict_variance')
      import :: c_ptr, c_int, c_double
      type(c_ptr), value :: model
      real(c_double), intent(in) :: R_q(*)
      real(c_double), intent(out) :: vE
      real(c_double), intent(out) :: vG(*)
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
  end interface

  ! =====================================================================
  ! Config types (Fortran derived types with defaults)
  ! =====================================================================

  !> GP/TP model configuration
  type, public, bind(C) :: ModelConfig
    real(c_double) :: sigma2 = 1.0d-8
    real(c_double) :: jitter_sigma2 = 1.0d-5
    real(c_double) :: magn_sigma2 = 0.0d0
    real(c_double) :: const_sigma2 = 0.0d0
    real(c_double) :: prior_mu = 0.0d0
    real(c_double) :: prior_nu = 20.0d0
    real(c_double) :: prior_s2 = 1.0d0
    integer(c_int) :: optim_alg = 0  ! GPR_OPT_SCG
    integer(c_int) :: max_iter = 400
    real(c_double) :: tol_func = 1.0d-4
    real(c_double) :: tol_sol = 1.0d-4
    integer(c_int) :: report_level = 0
    real(c_double) :: tp_hyperprior_a = 1.0d-20
    real(c_double) :: tp_hyperprior_b = 1.0d-20
    integer(c_int) :: use_zbl_prior_mean = 0
    integer(c_int) :: use_ff_prior_mean = 0
  end type

  !> NEB search configuration. Field order matches gpr_neb_config_t.
  type, public, bind(C) :: NEBConfig
    integer(c_int) :: mode = 2  ! GPR_NEB_OIE
    real(c_double) :: conv_tol = 0.05d0
    integer(c_int) :: max_outer_iter = 50
    integer(c_int) :: max_inner_iter = 100
    real(c_double) :: inner_step_size = 0.01d0
    real(c_double) :: spring_constant = 5.0d0
    integer(c_int) :: climbing_image = 1
    real(c_double) :: ci_activation_tol = 0.5d0
    integer(c_int) :: n_atoms = 0
    integer(c_int) :: use_idpp = 1
    integer(c_int) :: acquisition = 3  ! GPR_ACQ_THOMPSON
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
    integer(c_int) :: use_adaptive_trust = 1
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

  !> Minimizer configuration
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
    real(c_double) :: T_dimer = 0.01d0
    integer(c_int) :: conv_norm = 0  ! GPR_NORM_L2
    real(c_double) :: T_anglerot_init = 0.0873d0  ! radians
    integer(c_int) :: num_iter_initrot = 0
    real(c_double) :: T_anglerot_gp = 0.2d0
    integer(c_int) :: num_iter_rot_gp = 10
    integer(c_int) :: initrot_nogp = 0
    real(c_double) :: step_length = 0.1d0
    real(c_double) :: max_step_length = 0.2d0
    real(c_double) :: disp_max = 0.5d0
    real(c_double) :: ratio_at_limit = 0.4d0
    integer(c_int) :: num_bigiter = 100
    integer(c_int) :: num_iter = 500
    integer(c_int) :: num_bigiter_initloc = 1
    integer(c_int) :: num_bigiter_initparam = 2
    integer(c_int) :: islarge_num_iter = 1
    integer(c_int) :: eval_image1 = 0
    integer(c_int) :: divisor_T_dimer_gp = 0
    integer(c_int) :: use_prune = 0
    integer(c_int) :: start_prune_at = 10
    integer(c_int) :: nprune_vals = 3
    real(c_double) :: prune_threshold = 0.5d0
    real(c_double) :: cell(9) = 0.0d0
    real(c_double) :: gp_sigma2 = 1.0d-8
    real(c_double) :: gp_jitter = 1.0d-5
    integer(c_int) :: gp_max_iter = 400
    integer(c_int) :: uncertainty_mode = 0  ! GPR_UQ_MAP
    real(c_double) :: variance_accept_tau = 0.0d0
    real(c_double) :: variance_accept_tau_relative = 0.0d0
    integer(c_int) :: use_psis_laplace = 0
    integer(c_int) :: use_psis_deterministic = 1
    integer(c_int) :: use_delta_method = 0
    integer(c_int) :: use_zbl_prior_mean = 0
    integer(c_int) :: report_level = 0
    integer(c_int) :: es_use_adaptive_threshold = 0
    real(c_double) :: es_threshold = 1.2d0
    real(c_double) :: es_adaptive_A = 1.3d0
    real(c_double) :: es_adaptive_floor = 0.25d0
    real(c_double) :: es_t_min = 0.15d0
    real(c_double) :: es_delta_explore = 0.35d0
    integer(c_int) :: es_half_life = 50
    integer(c_int) :: use_ff_prior_mean = 0
  end type

  !> Outcome of a dimer search (gpr_dimer_report_t). max_oracle_calls is
  !> the one input: a budget of oracle calls, 0 for none.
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
  end type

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

    !> gpr_force_fn: energy and forces of n_atoms atoms. variance and box
    !> may be C_NULL_PTR. A failed evaluation sets a non-finite energy.
    subroutine gpr_force_interface(n_atoms, positions, atomic_nrs, forces, &
        energy, variance, box, user_data) bind(C)
      import :: c_long, c_int, c_double, c_ptr
      integer(c_long), value :: n_atoms
      real(c_double), intent(in) :: positions(3 * n_atoms)
      integer(c_int), intent(in) :: atomic_nrs(n_atoms)
      real(c_double), intent(out) :: forces(3 * n_atoms)
      real(c_double), intent(out) :: energy
      type(c_ptr), value :: variance, box, user_data
    end subroutine
  end interface

  public :: gpr_oracle_interface, gpr_force_interface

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
    module procedure atoms_simple_constructor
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
    procedure :: update => gpmodel_update
    procedure :: predict => gpmodel_predict
    procedure :: predict_variance => gpmodel_predict_variance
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
    procedure :: is_valid => neb_is_valid
    procedure :: release => neb_release
    procedure, private :: assign => neb_assign
    generic, public :: assignment(=) => assign
    final     :: neb_finalize
  end type

  ! =====================================================================
  ! Public module procedures
  ! =====================================================================

  public :: gpr_lj_energy
  public :: gpr_muller_brown_energy
  public :: gpr_leps_energy

  ! Version, ABI and errors
  public :: gpr_version_string, gpr_error_message, gpr_check_abi

  ! Runtime configuration (gprd/gprn --linalg-mode, --linalg-threads,
  ! --training-product-library)
  public :: gpr_set_linalg_mode, gpr_linalg_mode
  public :: gpr_set_linalg_threads
  public :: gpr_set_training_product, gpr_training_product_configured
  public :: gpr_check_model_package

  ! Searches
  public :: gpr_neb_search, gpr_dimer_search, gpr_minimize
  public :: gpr_dimer_config_defaults

contains

  ! ===================================================================
  ! AtomsConfig implementation
  ! ===================================================================

  !> Create a simple atoms configuration (N identical moving atoms)
  function atoms_simple_constructor(n_atoms) result(self)
    integer, intent(in) :: n_atoms
    type(AtomsConfig) :: self

    self%handle = c_gpr_atoms_create_simple(int(n_atoms, c_int))
    if (c_associated(self%handle)) allocate(self%references, source=1)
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

  !> Train model on observations
  subroutine gpmodel_train(self, R, E, G, n_obs, n_coords, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in) :: R(*), E(*), G(*)
    integer, intent(in) :: n_obs, n_coords
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_train(self%handle, R, E, G, &
        int(n_obs, c_int), int(n_coords, c_int))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Add observations and retrain
  subroutine gpmodel_update(self, R, E, G, n_new, n_coords, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in) :: R(*), E(*), G(*)
    integer, intent(in) :: n_new, n_coords
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_update(self%handle, R, E, G, &
        int(n_new, c_int), int(n_coords, c_int))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Predict energy and gradient at a query point
  subroutine gpmodel_predict(self, R_query, E_out, G_out, n_coords, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in) :: R_query(*)
    real(c_double), intent(out) :: E_out
    real(c_double), intent(out) :: G_out(*)
    integer, intent(in) :: n_coords
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_predict(self%handle, R_query, E_out, G_out, &
        int(n_coords, c_int))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Predict variance at a query point
  subroutine gpmodel_predict_variance(self, R_query, var_E, var_G, n_coords, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in) :: R_query(*)
    real(c_double), intent(out) :: var_E
    real(c_double), intent(out) :: var_G(*)
    integer, intent(in) :: n_coords
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_predict_variance(self%handle, R_query, var_E, var_G, &
        int(n_coords, c_int))
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Number of kernel lengthscale parameters
  function gpmodel_n_lengthscales(self) result(n)
    class(GPModel), intent(in) :: self
    integer :: n
    n = int(c_gpr_model_n_lengthscales(self%handle))
  end function

  !> Get lengthscale values
  subroutine gpmodel_get_lengthscales(self, out, ierr)
    class(GPModel), intent(in) :: self
    real(c_double), intent(out) :: out(*)
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_get_lengthscales(self%handle, out)
    if (present(ierr)) ierr = int(rc)
  end subroutine

  !> Set lengthscale values
  subroutine gpmodel_set_lengthscales(self, values, n, ierr)
    class(GPModel), intent(inout) :: self
    real(c_double), intent(in) :: values(*)
    integer, intent(in) :: n
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_model_set_lengthscales(self%handle, values, int(n, c_int))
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
    real(c_double), intent(out) :: positions(*)
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_neb_result_image_positions(self%handle, int(idx, c_int), &
        positions, int(n_coords, c_int))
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
    real(c_double), intent(in) :: x(*)
    integer, intent(in) :: n_atoms
    real(c_double), intent(in) :: epsilon, sigma
    real(c_double), intent(out) :: energy
    real(c_double), intent(out) :: gradient(*)
    integer, intent(out), optional :: ierr
    integer(c_int) :: rc

    rc = c_gpr_potential_lj(x, int(n_atoms, c_int), epsilon, sigma, &
        energy, gradient)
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

  !> gpr_dimer_config_defaults() of the loaded library; equal to a
  !> default-initialized DimerConfig.
  function gpr_dimer_config_defaults() result(config)
    type(DimerConfig) :: config
    config = c_gpr_dimer_config_defaults()
  end function

  !> Library version string, e.g. "0.3.0".
  function gpr_version_string() result(version)
    character(len=:), allocatable :: version
    version = from_c_string(c_gpr_version())
  end function

  !> Message of the last failing call on this thread.
  function gpr_error_message() result(message)
    character(len=:), allocatable :: message
    message = from_c_string(c_gpr_last_error())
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

  !> GP-accelerated NEB between R_initial and R_final with n_images
  !> intermediate images. On success result holds the path.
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
    integer(c_int) :: rc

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
    if (c_associated(handle)) then
      result%handle = handle
      allocate(result%references, source=1)
      rc = GPR_SUCCESS
    else
      rc = c_gpr_last_status()
      if (rc == GPR_SUCCESS) rc = GPR_ERR_INTERNAL
    end if
    call report_status(rc, stat, errmsg)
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

  !> GP-accelerated minimization from R_init. The first failed oracle
  !> evaluation ends the run with GPR_ERR_ORACLE.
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
