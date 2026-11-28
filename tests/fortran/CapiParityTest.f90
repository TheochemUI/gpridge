! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers
!
! Exercises Fortran ABI 1.12 parity additions on Lennard-Jones and Morse
! surfaces: predict_hessian, prediction_factors, fit_iterations,
! fit_stop_reason, set_rff_features/get_rff_selection, PotentialHandle with
! uncertainty channels, gpr_dimer_search_potential, gpr_train_phase_* and
! gpr_set_library_serial.

module capi_parity_callbacks
  use, intrinsic :: iso_c_binding
  implicit none
contains
  subroutine morse_force_u(n_atoms, positions, atomic_nrs, forces, energy, &
      energy_noise_rms, force_noise_rms, box, user_data) bind(C)
    integer(c_long), value :: n_atoms
    real(c_double), intent(in) :: positions(3 * n_atoms)
    integer(c_int), intent(in) :: atomic_nrs(n_atoms)
    real(c_double), intent(out) :: forces(3 * n_atoms), energy
    type(c_ptr), value :: energy_noise_rms, force_noise_rms, box, user_data
    real(c_double) :: dx, dy, dz, r, ex, one_minus, dE_dr, inv_r
    real(c_double), pointer :: en_ptr, fn_ptr
    integer(c_int) :: dummy_z

    dummy_z = atomic_nrs(1)
    dx = positions(4) - positions(1)
    dy = positions(5) - positions(2)
    dz = positions(6) - positions(3)
    r = sqrt(dx * dx + dy * dy + dz * dz)
    ex = exp(-1.5d0 * (r - 2.5d0))
    one_minus = 1.0d0 - ex
    energy = 0.5d0 * one_minus * one_minus - 0.5d0
    dE_dr = 2.0d0 * 0.5d0 * 1.5d0 * one_minus * ex
    inv_r = 0.0d0
    if (r > 0.0d0) inv_r = 1.0d0 / r
    forces(1) = dE_dr * dx * inv_r
    forces(2) = dE_dr * dy * inv_r
    forces(3) = dE_dr * dz * inv_r
    forces(4) = -forces(1)
    forces(5) = -forces(2)
    forces(6) = -forces(3)
    if (c_associated(energy_noise_rms)) then
      call c_f_pointer(energy_noise_rms, en_ptr)
      en_ptr = 1.0d-4
    end if
    if (c_associated(force_noise_rms)) then
      call c_f_pointer(force_noise_rms, fn_ptr)
      fn_ptr = 2.0d-4
    end if
  end subroutine

  subroutine flat_plateau_force(n_atoms, positions, atomic_nrs, forces, &
      energy, energy_noise_rms, box, user_data) bind(C)
    integer(c_long), value :: n_atoms
    real(c_double), intent(in) :: positions(3 * n_atoms)
    integer(c_int), intent(in) :: atomic_nrs(n_atoms)
    real(c_double), intent(out) :: forces(3 * n_atoms), energy
    type(c_ptr), value :: energy_noise_rms, box, user_data
    real(c_double) :: dummy_pos
    integer(c_int) :: dummy_z

    dummy_pos = positions(1)
    dummy_z = atomic_nrs(1)
    energy = 0.0d0
    forces = 0.0d0
  end subroutine
end module capi_parity_callbacks

program capi_parity_test
  use, intrinsic :: iso_c_binding
  use gpr_optim
  use capi_parity_callbacks
  implicit none

  integer, parameter :: n_obs = 5
  integer, parameter :: n_coords = 6
  integer, parameter :: cap = n_obs * (1 + n_coords)
  type(AtomsDescriptor) :: desc, simple_desc
  type(AtomsConfig) :: atoms
  type(ModelConfig) :: mcfg
  type(GPModel) :: model
  type(RFFSelection) :: rff_sel
  type(LJParams), target :: lj_p
  type(PotentialHandle) :: pot, plateau
  type(DimerConfig) :: dcfg
  type(DimerReport) :: drep
  real(c_double) :: R(n_obs * n_coords), E(n_obs), G(n_obs * n_coords)
  real(c_double) :: query(n_coords), v(n_coords), hv(n_coords)
  real(c_double) :: H(n_coords * n_coords), dot_val
  real(c_double) :: pf_e, pf_scale, pf_mean, kstar(cap), weights(cap)
  real(c_double) :: fac_s, sol_s, eig_s, ker_s, hes_s, cond_s
  real(c_double) :: f_out(n_coords), e_out, en_rms, fn_rms
  real(c_double) :: r_sad(n_coords), e_sad, orient(n_coords), r_init(n_coords)
  integer(c_int) :: z(2)
  integer :: i, j, ierr, order, iters, expected_iters, selected_optimizer
  logical :: hssvd_backend
  character(len=:), allocatable :: reason

  call gpr_check_abi()
  desc = gpr_atoms_config_defaults()
  simple_desc = gpr_atoms_simple(2)
  if (simple_desc%n_atoms_total /= 2) error stop 'atoms_simple mismatch'

  lj_p%n_atoms = 2
  lj_p%epsilon = 1.0d0
  lj_p%sigma = 1.0d0

  R = 0.0d0
  do i = 0, n_obs - 1
    R(i * n_coords + 4) = 1.0d0 + 0.12d0 * i
    R(i * n_coords + 5) = 0.04d0 * i
    call gpr_oracle_lj(n_coords, R(i * n_coords + 1:(i + 1) * n_coords), &
        E(i + 1), G(i * n_coords + 1:(i + 1) * n_coords), c_loc(lj_p))
  end do

  atoms = AtomsConfig(2)
  mcfg = gpr_model_config_defaults()
  mcfg%max_iter = 25
  mcfg%report_level = 0
  model = GPModel(GPR_MODEL_GP)
  call model%init(mcfg, atoms, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'model init failed'
  call model%get_hyperparameter_optimizer(selected_optimizer, ierr)
  if (ierr /= GPR_SUCCESS .or. selected_optimizer /= GPR_HYPEROPT_SCG) &
      error stop 'default hyperparameter optimizer mismatch'
  call model%set_hyperparameter_optimizer(GPR_HYPEROPT_MAP_LBFGS, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'set hyperparameter optimizer failed'
  call model%get_hyperparameter_optimizer(selected_optimizer, ierr)
  if (ierr /= GPR_SUCCESS .or. &
      selected_optimizer /= GPR_HYPEROPT_MAP_LBFGS) &
      error stop 'hyperparameter optimizer round trip failed'
  call model%set_hyperparameter_optimizer(GPR_HYPEROPT_SCG, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'restore default optimizer failed'
  call model%get_hssvd_backend(hssvd_backend, ierr)
  if (ierr /= GPR_SUCCESS .or. .not. hssvd_backend) &
      error stop 'HS-SVD backend default'
  call model%set_hssvd_backend(.false., ierr)
  if (ierr /= GPR_SUCCESS) error stop 'HS-SVD backend disable'
  call model%get_hssvd_backend(hssvd_backend, ierr)
  if (ierr /= GPR_SUCCESS .or. hssvd_backend) &
      error stop 'HS-SVD backend disable mismatch'
  call model%set_hssvd_backend(.true., ierr)
  if (ierr /= GPR_SUCCESS) error stop 'HS-SVD backend enable'

  call gpr_set_library_serial(.true.)
  call gpr_train_phase_reset()
  call model%train(R, E, G, n_obs, n_coords, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'model train failed'
  call gpr_set_library_serial(.false.)

  call gpr_train_phase_read(factor_s=fac_s, solve_s=sol_s, eigen_s=eig_s, &
      kernel_s=ker_s, hessian_s=hes_s)
  call gpr_train_phase_read_leaves(condition_s=cond_s)
  if (cond_s < 0.0d0) error stop 'negative condition_s'

  ! The stop reason names the optimizer configuration. rgmin ("library"): 18
  ! SCG plus L-BFGS fallback steps. Builtin SCG ("tolerances",
  ! -Duse_rgmin=disabled): 14 SCG steps.
  iters = model%fit_iterations()
  reason = model%fit_stop_reason()
  select case (trim(reason))
  case ('library')
    expected_iters = 18
  case ('tolerances')
    expected_iters = 14
  case default
    error stop 'unpinned fit_stop_reason'
  end select
  if (iters /= expected_iters) error stop 'fit_iterations differs from its pin'

  query = [0.0d0, 0.0d0, 0.0d0, 1.2d0, 0.02d0, 0.0d0]
  v = [0.1d0, -0.2d0, 0.3d0, 0.7d0, -0.4d0, 0.2d0]
  call model%predict_hessian(query, H, n_coords, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'predict_hessian failed'
  call model%predict_hessian_action(query, v, hv, n_coords, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'predict_hessian_action failed'
  do i = 1, n_coords
    dot_val = 0.0d0
    do j = 1, n_coords
      dot_val = dot_val + H((i - 1) * n_coords + j) * v(j)
    end do
    if (abs(dot_val - hv(i)) > 1.0d-8) error stop 'H*v /= Hv'
  end do

  call model%prediction_factors(query, n_coords, pf_e, pf_scale, pf_mean, &
      kstar, weights, order, ierr)
  if (ierr /= GPR_SUCCESS .or. order <= 0) error stop 'prediction_factors failed'

  call model%set_rff_features(0, 0.0d0, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'set_rff_features failed'
  call model%get_rff_selection(rff_sel, ierr)
  if (ierr /= GPR_SUCCESS .or. rff_sel%automatic /= 0) &
      error stop 'get_rff_selection failed'

  ! A refused predict_hessian clears H_out. The model is still trained
  ! here: a later rigid-null toggle drops the factorization, and an
  ! untrained model reports that instead of the bad count.
  H = -99.0d0
  call model%predict_hessian(query, H, -1, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'expected invalid arg for predict_hessian'
  if (any(H /= 0.0d0)) error stop 'predict_hessian left H stale on failure'

  pf_e = -99.0d0
  pf_scale = -99.0d0
  pf_mean = -99.0d0
  kstar = -99.0d0
  weights = -99.0d0
  order = -99
  call model%prediction_factors(query, -1, pf_e, pf_scale, pf_mean, &
      kstar, weights, order, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'expected invalid arg for prediction_factors'
  if (order /= 0 .or. abs(pf_e) > 0.0d0 .or. abs(pf_scale) > 0.0d0 .or. &
      abs(pf_mean) > 0.0d0) &
      error stop 'prediction_factors left scalar outputs undefined on failure'
  if (any(abs(kstar) > 0.0d0) .or. any(abs(weights) > 0.0d0)) &
      error stop 'prediction_factors left vector outputs undefined on failure'

  if (model%get_rigid_null_deflation(ierr)) &
      error stop 'rigid_null_deflation default /= false'
  if (ierr /= GPR_SUCCESS) error stop 'get_rigid_null_deflation failed'
  call model%set_rigid_null_deflation(.true., ierr)
  if (ierr /= GPR_SUCCESS) error stop 'set_rigid_null_deflation(.true.) failed'
  if (.not. model%get_rigid_null_deflation(ierr)) &
      error stop 'rigid_null_deflation after enable /= true'
  call model%set_rigid_null_deflation(.false., ierr)
  if (ierr /= GPR_SUCCESS) error stop 'set_rigid_null_deflation(.false.) failed'

  ! PotentialHandle with uncertainty on Morse surface
  pot = gpr_potential_from_force_with_uncertainty(morse_force_u)
  r_init = [0.0d0, 0.0d0, 0.0d0, 2.7d0, 0.0d0, 0.0d0]
  z = [29_c_int, 29_c_int]
  call pot%force_with_uncertainty(2, r_init, z, f_out, e_out, en_rms, fn_rms)
  if (abs(en_rms - 1.0d-4) > 1.0d-12 .or. abs(fn_rms - 2.0d-4) > 1.0d-12) &
      error stop 'uncertainty channels mismatch'

  ! Uncertified force stop via gpr_dimer_search_potential
  plateau = gpr_potential_from_force(flat_plateau_force)
  dcfg = gpr_dimer_config_defaults()
  dcfg%report_level = 0
  dcfg%T_dimer = 0.1d0
  orient = [0.0d0, 0.0d0, 0.0d0, 1.0d0, 0.0d0, 0.0d0]
  call gpr_dimer_search_potential(plateau, atoms, r_init, orient, dcfg, &
      r_sad, e_sad, report=drep)
  if (drep%converged /= 0 .or. drep%stop /= GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP) &
      error stop 'expected uncertified_force_stop'

  if (len_trim(gpr_last_error()) > 10000) error stop 'unreachable'

  rff_sel%accepted = -99
  rff_sel%automatic = -99
  rff_sel%energy_tolerance = -99.0d0
  call model%release()
  call model%get_rff_selection(rff_sel, ierr)
  if (ierr /= GPR_ERR_NULL_HANDLE) error stop 'expected null handle for get_rff_selection'
  if (rff_sel%accepted /= 0 .or. rff_sel%automatic /= 0 .or. &
      abs(rff_sel%energy_tolerance) > 0.0d0) &
      error stop 'get_rff_selection left outputs undefined on failure'

  deallocate(reason)
  print '(a)', 'fortran capi parity test passed'
end program capi_parity_test
