! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers
!
! A caller compiled with the frozen ABI 1.14 NEBConfig layout.
program neb_abi_1_14_caller_test
  use, intrinsic :: iso_c_binding
  implicit none

  integer(c_int), parameter :: GPR_SUCCESS = 0
  integer(c_int), parameter :: n_coords = 9, n_interior = 5

  type, bind(C) :: NEBConfig114
    integer(c_int) :: mode = 4
    real(c_double) :: conv_tol = 0.05d0
    integer(c_int) :: max_outer_iter = 200
    integer(c_int) :: max_inner_iter = 100
    real(c_double) :: inner_step_size = 0.01d0
    real(c_double) :: spring_constant = 5.0d0
    integer(c_int) :: climbing_image = 1
    real(c_double) :: ci_activation_tol = 0.5d0
    integer(c_int) :: n_atoms = 0
    integer(c_int) :: use_idpp = 0
    integer(c_int) :: acquisition = 7
    real(c_double) :: ucb_kappa = 1.0d0
    integer(c_int) :: evals_per_iter = 1
    integer(c_int) :: use_triplet = 0
    integer(c_int) :: seed = 42
    integer(c_int) :: verbose = 1
    integer(c_int) :: uncertainty_mode = 0
    integer(c_int) :: use_psis_laplace = 0
    integer(c_int) :: use_psis_deterministic = 1
    integer(c_int) :: use_delta_method = 0
    integer(c_int) :: use_zbl_prior_mean = 0
    integer(c_int) :: rff_features = 0
    integer(c_int) :: hyperparameter_mode = 0
    integer(c_int) :: hyperparameter_objective = 0
    integer(c_int) :: max_inner_iter_gp = 0
    real(c_double) :: inner_conv_tol = 1.0d-3
    integer(c_int) :: trust_metric = 2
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

  interface
    type(c_ptr) function c_gpr_neb_search(oracle, user_data, initial, final, &
        n, images, config) bind(C, name='gpr_neb_search')
      import :: c_ptr, c_funptr, c_double, c_int
      type(c_funptr), value :: oracle
      type(c_ptr), value :: user_data, config
      real(c_double), intent(in) :: initial(*), final(*)
      integer(c_int), value :: n, images
    end function

    integer(c_int) function c_gpr_neb_result_image_positions(result, image, &
        output, n) bind(C, name='gpr_neb_result_image_positions')
      import :: c_ptr, c_double, c_int
      type(c_ptr), value :: result
      integer(c_int), value :: image, n
      real(c_double), intent(out) :: output(*)
    end function

    subroutine c_gpr_neb_result_destroy(result) &
        bind(C, name='gpr_neb_result_destroy')
      import :: c_ptr
      type(c_ptr), value :: result
    end subroutine
  end interface

  type(NEBConfig114), target :: config
  integer(c_int8_t), pointer :: bytes(:)
  type(c_ptr) :: result
  real(c_double) :: image(n_coords)
  real(c_double), parameter :: initial(n_coords) = [ &
      -0.5612310241546865d0, 0.0d0, 0.0d0, 0.5612310241546865d0, 0.0d0, &
      0.0d0, -0.75d0, 0.95d0, 0.15d0]
  real(c_double), parameter :: final(n_coords) = [ &
      -0.5612310241546865d0, 0.0d0, 0.0d0, 0.5612310241546865d0, 0.0d0, &
      0.0d0, 0.75d0, -0.95d0, 0.35d0]
  real(c_double), parameter :: expected(3) = [ &
      -0.467124053524d0, 0.798253853382d0, 0.443868271495d0]

  if (c_sizeof(config) /= 280_c_size_t) error stop 'ABI 1.14 size changed'
  call c_f_pointer(c_loc(config), bytes, [280])
  bytes(277:280) = int(z'A5', c_int8_t)
  config%mode = 0
  config%max_outer_iter = 0
  config%n_atoms = 3
  config%use_idpp = 1
  config%verbose = 0

  result = c_gpr_neb_search(c_funloc(quadratic_oracle), c_null_ptr, initial, &
      final, n_coords, n_interior, c_loc(config))
  if (.not. c_associated(result)) error stop 'garbage padding rejected'
  if (c_gpr_neb_result_image_positions(result, 1_c_int, image, n_coords) /= &
      GPR_SUCCESS) error stop 'image read failed'
  if (maxval(abs(image(7:9) - expected)) > 1.0d-9) &
      error stop 'old Fortran caller did not receive SIDPP'
  call c_gpr_neb_result_destroy(result)
  print '(a)', 'NebAbi114CallerTest: 0xA5 padding ignored; SIDPP default'

contains

  subroutine quadratic_oracle(n, positions, energy, gradient, user_data) bind(C)
    integer(c_int), value :: n
    real(c_double), intent(in) :: positions(*)
    real(c_double), intent(out) :: energy, gradient(*)
    type(c_ptr), value :: user_data
    integer :: i
    energy = 0.0d0
    do i = 1, n
      energy = energy + positions(i) * positions(i)
      gradient(i) = 2.0d0 * positions(i)
    end do
    if (c_associated(user_data)) error stop 'unexpected user data'
  end subroutine

end program
