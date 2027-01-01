! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers
!
! The C API additions of ABI 2.1 through the Fortran wrappers: a kept
! hyperparameter fit, a potential named in the registry, an rgmin method
! and a restart path, the kernel-tile thread count, and the build report.

program capi_gaps_test
  use, intrinsic :: iso_c_binding
  use, intrinsic :: ieee_arithmetic
  use gpridge
  implicit none

  type(AtomsConfig) :: atoms
  type(ModelConfig) :: config
  type(GPModel) :: model
  type(PotentialHandle) :: lj, missing, engine
  type(MinimizeConfig) :: min_cfg
  real(c_double) :: positions(6), energy(2), gradient(6)
  real(c_double) :: scales(8), stored(8), likelihood, final_r(3), final_e
  real(c_double) :: final_g(3), force(3), box(9), r(3)
  integer :: ierr, failed, n_scales, i, calls, previous
  integer :: z(1)
  logical :: converged
  character(len=:), allocatable :: reason, report, version

  call gpr_check_abi()
  if (GPR_C_ABI_MAJOR /= 2 .or. GPR_C_ABI_MINOR /= 1) error stop 'ABI version'
  if (GPR_HOPT_SCG /= 0 .or. GPR_HOPT_INLA /= 1 .or. &
      GPR_HOPT_MAP_LBFGS /= 2 .or. GPR_HOPT_RGMIN_SCG /= 3 .or. &
      GPR_HOPT_RGMIN_OPT /= 4) error stop 'hyperparameter modes'

  atoms = AtomsConfig(1)
  config = gpr_model_config_defaults()
  config%sigma2 = 1.0d-8
  config%jitter_sigma2 = 0.0d0
  config%max_iter = 1
  config%tol_func = 1.0d-18
  config%tol_sol = 1.0d-18
  config%report_level = 0
  model = GPModel(GPR_MODEL_GP)
  call model%init(config, atoms, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'init'
  call model%set_fit_rows(0, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'fit rows'
  n_scales = model%n_lengthscales()
  if (n_scales < 1 .or. n_scales > 8) error stop 'length scale count'

  positions = [0.2d0, -0.3d0, 0.4d0, 0.2d0, -0.3d0, 0.4d0]
  energy = [0.0d0, 1.0d0]
  gradient = 0.0d0
  call model%train(positions, energy, gradient, 2, 3, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'contradicting train'
  failed = -1
  likelihood = 0.0d0
  call model%fit_kept(failed, reason, likelihood, scales(1:n_scales), ierr)
  if (ierr /= GPR_SUCCESS) error stop 'fit_kept'
  if (failed /= 1) error stop 'contradicting fit did not fail'
  if (len(reason) == 0 .or. reason == 'unset') error stop 'stop reason'
  call model%get_lengthscales(stored(1:n_scales), ierr)
  if (ierr /= GPR_SUCCESS) error stop 'get lengthscales'
  do i = 1, n_scales
    if (scales(i) /= stored(i)) error stop 'kept scales'
  end do

  positions = [0.0d0, 0.0d0, 0.0d0, 0.4d0, -0.2d0, 0.1d0]
  energy = [0.5d0, 0.5d0]
  model = GPModel(GPR_MODEL_GP)
  call model%init(config, atoms, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'constant init'
  call model%set_fit_rows(0, ierr)
  call model%train(positions, energy, gradient, 2, 3, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'constant train'
  call model%fit_kept(failed, reason, likelihood, scales(1:n_scales), ierr)
  if (ierr /= GPR_SUCCESS .or. failed /= 1) error stop 'constant fit'

  energy(2) = ieee_value(0.0d0, ieee_quiet_nan)
  model = GPModel(GPR_MODEL_GP)
  call model%init(config, atoms, ierr)
  call model%set_fit_rows(0, ierr)
  call model%train(positions, energy, gradient, 2, 3, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'NaN train'
  if (index(gpr_last_error_message(), 'finite joint observations') == 0) &
      error stop 'NaN message'
  failed = 7
  call model%fit_kept(failed, reason, likelihood, scales(1:n_scales), ierr)
  if (ierr /= GPR_ERR_NOT_TRAINED .or. failed /= 7) error stop 'NaN kept'

  lj = gpr_potential_from_name('lj', stat=ierr)
  if (ierr /= GPR_SUCCESS .or. .not. lj%is_valid()) error stop 'lj'
  z = 1
  box = 0.0d0
  box(1) = 20.0d0
  box(5) = 20.0d0
  box(9) = 20.0d0
  r = 0.0d0
  call lj%force(1, r, z, force, final_e, box=box, stat=ierr)
  if (ierr /= GPR_SUCCESS .or. final_e /= final_e) error stop 'lj force'

  missing = gpr_potential_from_name('not-a-potential', stat=ierr)
  if (ierr == GPR_SUCCESS .or. missing%is_valid()) error stop 'unknown name'
  if (len(gpr_last_error_message()) == 0) error stop 'unknown message'
  engine = gpr_potential_from_name('nwchem', 'library=libnwchemc.so', ierr)
  if (ierr == GPR_SUCCESS .or. engine%is_valid()) error stop 'missing engine'
  if (len(gpr_last_error_message()) == 0) error stop 'engine message'

  min_cfg = gpr_minimize_config_defaults()
  min_cfg%max_iter = 1
  min_cfg%max_oracle_calls = 2
  min_cfg%n_initial_perturb = 0
  min_cfg%verbose = 0
  call gpr_minimize_potential(lj, z, box, r, atoms, min_cfg, final_r, &
      final_e, converged, calls, ierr)
  if (ierr /= GPR_SUCCESS .and. ierr /= GPR_ERR_NOT_CONVERGED) &
      error stop 'minimize potential'

  call gpr_neb_request_rgmin_method('lbfgs', ierr)
  if (ierr /= GPR_SUCCESS) error stop 'lbfgs'
  call gpr_neb_request_rgmin_method('newton', ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'newton'
  call gpr_neb_request_restart('no-such-gp-state-directory', ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'missing restart'
  call gpr_neb_request_restart('', ierr)
  if (ierr /= GPR_SUCCESS) error stop 'clear restart'

  previous = gpr_tile_threads()
  call gpr_set_tile_threads(3, ierr)
  if (ierr /= GPR_SUCCESS .or. gpr_tile_threads() /= 3) error stop 'tile threads'
  call gpr_set_tile_threads(0, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG .or. gpr_tile_threads() /= 3) &
      error stop 'tile threads rejected'
  if (previous < 1) previous = 1
  call gpr_set_tile_threads(previous, ierr)

  version = gpr_version_string()
  report = gpr_build_report()
  if (index(report, version) == 0) error stop 'build report version'
  if (index(report, 'eigen ') == 0 .or. index(report, 'rgmin ') == 0) &
      error stop 'build report libraries'
  ! The leak sanitizer runs before this program's allocatables are
  ! released, so they are released here.
  deallocate(reason, version, report)
end program capi_gaps_test
