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
  integer(c_int), parameter, public :: GPR_ERR_INTERNAL     = -99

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

    ! Dimer saddle search (C symbol gpr_dimer_search).
    integer(c_int) function c_gpr_dimer_search(force_fn, user_data, atoms, &
        R_init, orient_init, config, R_obs, E_obs, G_obs, n_init_obs, &
        R_saddle, E_saddle, orient_out, curvature, n_force_calls, &
        n_gp_calls) bind(C, name='gpr_dimer_search')
      import :: c_ptr, c_int, c_double, c_funptr
      type(c_funptr), value :: force_fn
      type(c_ptr), value :: user_data, atoms
      real(c_double), intent(in) :: R_init(*), orient_init(*)
      type(*), intent(in) :: config  ! gpr_dimer_config_t
      real(c_double), intent(in) :: R_obs(*), E_obs(*), G_obs(*)
      integer(c_int), value :: n_init_obs
      real(c_double), intent(out) :: R_saddle(*), E_saddle
      real(c_double), intent(out) :: orient_out(*), curvature
      integer(c_int), intent(out) :: n_force_calls, n_gp_calls
    end function

    ! NEB search
    type(c_ptr) function c_gpr_neb_search(oracle, user_data, R_i, R_f, &
        n_coords, n_images, config) bind(C, name='gpr_neb_search')
      import :: c_ptr, c_int, c_double, c_funptr
      type(c_funptr), value :: oracle
      type(c_ptr), value :: user_data
      real(c_double), intent(in) :: R_i(*), R_f(*)
      integer(c_int), value :: n_coords, n_images
      type(*), intent(in) :: config  ! gpr_neb_config_t
    end function

    ! Minimize
    integer(c_int) function c_gpr_minimize(oracle, user_data, R_init, &
        n_coords, atoms, config, R_final, E_final, G_final, &
        conv, n_calls) bind(C, name='gpr_minimize')
      import :: c_ptr, c_int, c_double, c_funptr
      type(c_funptr), value :: oracle
      type(c_ptr), value :: user_data, atoms
      real(c_double), intent(in) :: R_init(*)
      integer(c_int), value :: n_coords
      type(*), intent(in) :: config  ! gpr_minimize_config_t
      real(c_double), intent(out) :: R_final(*), E_final
      real(c_double), intent(out) :: G_final(*)
      integer(c_int), intent(out) :: conv, n_calls
    end function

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

end module gpr_optim
