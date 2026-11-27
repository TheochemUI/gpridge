! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers
!
! The GPModel wrappers take assumed-shape arrays and refuse a buffer that is
! shorter than the call needs, with GPR_ERR_INVALID_ARG. A refused call leaves
! its output unwritten, except a Hessian: that dummy is intent(out), and a
! refusal defines it without writing past a short slice.

program extent_check_test
  use, intrinsic :: iso_c_binding
  use gpr_optim
  implicit none

  integer, parameter :: n_obs = 3
  integer, parameter :: n_restart_obs = 5
  integer, parameter :: n_coords = 6
  real(c_double), parameter :: sentinel = -7.25d0

  type(AtomsConfig) :: atoms
  type(GPModel) :: model
  type(ModelConfig) :: config
  type(MarginalLikelihoodReport) :: fit_report
  type(CalibrationReport) :: calibration_report
  type(NoiseFloorReport) :: floor_report
  real(c_double) :: interval_lo(2), interval_hi(2)
  real(c_double) :: R(n_obs * n_coords), E(n_obs), G(n_obs * n_coords)
  real(c_double) :: restart_R(n_restart_obs * n_coords), restart_E(n_restart_obs)
  real(c_double) :: restart_G(n_restart_obs * n_coords)
  real(c_double) :: query(2 * n_coords)
  real(c_double) :: e_ref, g_ref(n_coords), ve_ref, vg_ref(n_coords)
  real(c_double) :: e_out, g_out(n_coords), ve_out, vg_out(n_coords)
  real(c_double) :: be(2), bg(2 * n_coords), bve(2), bvg(2 * n_coords)
  real(c_double) :: direction(n_coords), hv(n_coords), h(n_coords * n_coords)
  real(c_double) :: gradient(6), energy
  real(c_double) :: append_gradient(n_coords), append_energy
  real(c_double), allocatable :: ls(:)
  integer :: ierr, i, n_ls, restarts
  logical :: supported

  do i = 0, n_obs - 1
    R(i * n_coords + 1:(i + 1) * n_coords) = &
        [0.0d0, 0.0d0, 0.0d0, 1.0d0 + 0.15d0 * i, 0.05d0 * i, 0.0d0]
    call gpr_lj_energy(R(i * n_coords + 1:(i + 1) * n_coords), 2, 1.0d0, &
        1.0d0, E(i + 1), G(i * n_coords + 1:(i + 1) * n_coords), ierr)
    if (ierr /= GPR_SUCCESS) error stop 'lj failed'
  end do
  query = [0.0d0, 0.0d0, 0.0d0, 1.2d0, 0.02d0, 0.0d0, &
           0.0d0, 0.0d0, 0.0d0, 3.0d0, 0.1d0, 0.0d0]

  atoms = AtomsConfig(2)
  config%max_iter = 20
  config%report_level = 0
  model = GPModel(GPR_MODEL_GP)
  call model%init(config, atoms, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'init failed'

  ! train and update: every array is measured
  call model%train(R(1:n_obs * n_coords - 1), E, G, n_obs, n_coords, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short R accepted by train'
  call model%train(R, E(1:n_obs - 1), G, n_obs, n_coords, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short E accepted by train'
  call model%train(R, E, G(1:n_obs * n_coords - 1), n_obs, n_coords, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short G accepted by train'
  if (model%n_observations() /= 0) error stop 'a refused train kept data'
  call model%train(R, E, G, n_obs, n_coords, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'train failed'
  call model%update(R(1:n_coords - 1), E(1:1), G(1:n_coords), 1, n_coords, &
      ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short R accepted by update'
  if (model%n_observations() /= n_obs) error stop 'a refused update kept data'
  call model%update(R(1:n_coords), E(1:1), G(1:n_coords), 1, n_coords, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'update failed'

  ! point predictions
  call model%predict(query(1:n_coords), e_ref, g_ref, n_coords, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'predict failed'
  call model%predict(query(1:n_coords - 1), e_out, g_out, n_coords, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short query accepted'
  g_out = sentinel
  call model%predict(query(1:n_coords), e_out, g_out(1:n_coords - 1), &
      n_coords, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short G_out accepted'
  if (any(g_out /= sentinel)) error stop 'a refused predict wrote G_out'
  ! a slice of a longer array and a strided section both work
  call model%predict(query(7:12), e_out, g_out, n_coords, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'predict on a slice failed'
  call model%predict([query(1), query(2), query(3), query(4), query(5), &
      query(6)], e_out, g_out, n_coords, ierr)
  if (ierr /= GPR_SUCCESS .or. e_out /= e_ref) error stop 'predict differs'

  call model%predict_variance(query(1:n_coords), ve_ref, vg_ref, n_coords, &
      ierr)
  if (ierr /= GPR_SUCCESS) error stop 'predict_variance failed'
  vg_out = sentinel
  call model%predict_variance(query(1:n_coords), ve_out, &
      vg_out(1:n_coords - 1), n_coords, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short var_G accepted'
  if (any(vg_out /= sentinel)) error stop 'a refused variance wrote var_G'

  ! ABI 1.14 interval and the noise it certifies; short buffers are refused
  interval_lo = sentinel
  interval_hi = sentinel
  call model%predict_energy_variance_interval(query(1:n_coords), 1, n_coords, &
      interval_lo(1:0), interval_hi, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short lower accepted by interval'
  if (any(interval_hi /= sentinel)) error stop 'a refused interval wrote upper'
  call model%predict_energy_variance_interval(query(1:n_coords), 1, n_coords, &
      interval_lo, interval_hi, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'interval failed'
  if (interval_lo(1) > interval_hi(1)) error stop 'interval is reversed'
  call model%noise_floor_report(floor_report, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'noise floor report failed'
  if (floor_report%sigma2_floored < floor_report%sigma2_requested) &
      error stop 'floor lowered the noise'
  if (floor_report%sigma2_interval < floor_report%sigma2_floored) &
      error stop 'interval noise below the floored noise'
  if ((floor_report%floor_active == 1) .neqv. &
      (floor_report%sigma2_floored > floor_report%sigma2_requested)) &
      error stop 'floor_active disagrees with the noises'

  g_out = sentinel
  vg_out = sentinel
  call model%predict_full(query(1:n_coords), e_out, g_out(1:n_coords - 1), &
      ve_out, vg_out, n_coords, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short G_out accepted by full'
  call model%predict_full(query(1:n_coords), e_out, g_out, ve_out, &
      vg_out(1:n_coords - 1), n_coords, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short var_G accepted by full'
  if (any(g_out /= sentinel) .or. any(vg_out /= sentinel)) &
    error stop 'a refused full prediction wrote an output'
  call model%predict_full(query(1:n_coords), e_out, g_out, ve_out, vg_out, &
      n_coords, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'predict_full failed'
  if (e_out /= e_ref .or. ve_out /= ve_ref) error stop 'full differs'
  if (any(g_out /= g_ref) .or. any(vg_out /= vg_ref)) error stop 'full differs'

  ! batch
  call model%predict_batch(query(1:2 * n_coords - 1), be, bg, 2, n_coords, &
      ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short batch queries accepted'
  be = sentinel
  call model%predict_batch(query, be(1:1), bg, 2, n_coords, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short batch E_out accepted'
  if (any(be /= sentinel)) error stop 'a refused batch wrote E_out'
  call model%predict_batch(query, be, bg(1:2 * n_coords - 1), 2, n_coords, &
      ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short batch G_out accepted'
  call model%predict_batch(query, be, bg, 2, n_coords, ierr, var_E=bve(1:1))
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short batch var_E accepted'
  call model%predict_batch(query, be, bg, 2, n_coords, ierr, &
      var_G=bvg(1:2 * n_coords - 1))
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short batch var_G accepted'
  call model%predict_batch(query, be, bg, 2, n_coords, ierr, var_E=bve, &
      var_G=bvg)
  if (ierr /= GPR_SUCCESS) error stop 'predict_batch failed'
  if (be(1) /= e_ref) error stop 'batch differs from the point prediction'
  call model%predict_batch(query, be, bg, 2, n_coords, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'predict_batch without variances failed'

  ! Hessian, Hessian action and prediction support use the checked calls.
  ! A refused Hessian defines the dummy it was given and does not write
  ! past a short slice.
  h = sentinel
  call model%predict_hessian(query(1:n_coords - 1), h, n_coords, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short Hessian query accepted'
  if (any(h /= 0.0d0)) error stop 'a refused Hessian left H stale'
  h = sentinel
  call model%predict_hessian(query(1:n_coords), h(1:n_coords * n_coords - 1), &
      n_coords, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short Hessian output accepted'
  if (any(h(1:n_coords * n_coords - 1) /= 0.0d0)) &
      error stop 'a refused Hessian left its output stale'
  if (h(n_coords * n_coords) /= sentinel) &
      error stop 'a refused Hessian wrote past its output'
  call model%predict_hessian(query(1:n_coords), h, n_coords, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'Hessian failed'
  direction = [0.3d0, -0.7d0, 0.2d0, 0.5d0, 1.1d0, -0.4d0]
  hv = sentinel
  call model%predict_hessian_action(query(1:n_coords - 1), direction, hv, &
      n_coords, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short HVP query accepted'
  call model%predict_hessian_action(query(1:n_coords), &
      direction(1:n_coords - 1), hv, n_coords, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short HVP direction accepted'
  call model%predict_hessian_action(query(1:n_coords), direction, &
      hv(1:n_coords - 1), n_coords, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short HVP output accepted'
  if (any(hv /= sentinel)) error stop 'a refused HVP wrote its output'
  call model%predict_hessian_action(query(1:n_coords), direction, hv, &
      n_coords, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'HVP failed'
  supported = .true.
  call model%prediction_supported(query(1:n_coords - 1), n_coords, supported, &
      ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short support query accepted'
  if (.not. supported) error stop 'a refused support query wrote its output'
  call model%prediction_supported(R(1:n_coords), n_coords, supported, ierr)
  if (ierr /= GPR_SUCCESS .or. .not. supported) &
    error stop 'training geometry is unsupported'

  ! lengthscales
  n_ls = model%n_lengthscales()
  if (n_ls < 1) error stop 'no lengthscales'
  allocate(ls(n_ls))
  call model%get_lengthscales(ls(1:n_ls - 1), ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short lengthscale buffer'
  ls = sentinel
  call model%get_lengthscales(ls, ierr)
  if (ierr /= GPR_SUCCESS .or. any(ls == sentinel)) &
    error stop 'get_lengthscales failed'
  call model%set_lengthscales(ls(1:n_ls - 1), n_ls, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short lengthscale values'
  call model%set_lengthscales(ls, n_ls, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'set_lengthscales failed'

  ! ABI 1.13 study workflow. Short inputs leave reports and model state alone.
  call model%release()
  config%max_iter = 400
  model = GPModel(GPR_MODEL_GP)
  call model%init(config, atoms, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'study model init failed'
  fit_report%objective = sentinel
  fit_report%log_determinant = sentinel
  fit_report%quadratic = sentinel
  ls = sentinel
  call model%train_marginal_likelihood(R(1:n_obs * n_coords - 1), E, G, &
      n_obs, n_coords, fit_report, ls, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short evidence R accepted'
  if (fit_report%objective /= sentinel .or. any(ls /= sentinel)) &
    error stop 'a refused evidence fit wrote outputs'
  call model%train_marginal_likelihood(R, E, G, n_obs, n_coords, fit_report, &
      ls, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'evidence fit failed'
  if (fit_report%n_lengthscales /= n_ls) error stop 'evidence report mismatch'
  restarts = -1
  call model%fit_restarts(restarts, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'fit_restarts failed'
  if (restarts /= 0) error stop 'normal evidence fit unexpectedly restarted'

  call gpr_lj_energy(query(1:n_coords), 2, 1.0d0, 1.0d0, append_energy, &
      append_gradient, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'append oracle failed'
  call model%append_fixed(query(1:n_coords - 1), [append_energy], &
      append_gradient, 1, n_coords, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short fixed append accepted'
  if (model%n_observations() /= n_obs) error stop 'refused append kept data'
  call model%append_fixed(query(1:n_coords), [append_energy], append_gradient, &
      1, n_coords, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'fixed append failed'

  calibration_report%calibration_scale = sentinel
  call model%calibrate_forces(query(n_coords + 1:2 * n_coords - 1), &
      G(1:n_coords), 1, n_coords, 0.95d0, calibration_report, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short calibration R accepted'
  if (calibration_report%calibration_scale /= sentinel) &
    error stop 'a refused calibration wrote its report'
  call gpr_lj_energy(query(n_coords + 1:2 * n_coords), 2, 1.0d0, 1.0d0, &
      energy, gradient, ierr)
  call model%calibrate_forces(query(n_coords + 1:2 * n_coords), gradient, 1, &
      n_coords, 0.95d0, calibration_report, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'force calibration failed'
  if (calibration_report%components <= 0 .or. &
      calibration_report%components > n_coords) &
    error stop 'force calibration component mismatch'

  calibration_report%calibration_scale = sentinel
  call model%calibrate_loo(0.0d0, calibration_report, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'invalid LOO probability accepted'
  if (calibration_report%calibration_scale /= sentinel) &
    error stop 'a refused LOO calibration wrote its report'
  call model%calibrate_loo(0.95d0, calibration_report, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'LOO calibration failed'
  if (calibration_report%components <= 0) &
    error stop 'LOO calibration component mismatch'

  ! the analytic potential
  gradient = sentinel
  call gpr_lj_energy(R(1:5), 2, 1.0d0, 1.0d0, energy, gradient, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short LJ positions accepted'
  call gpr_lj_energy(R(1:6), 2, 1.0d0, 1.0d0, energy, gradient(1:5), ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short LJ gradient accepted'
  if (any(gradient /= sentinel)) error stop 'a refused LJ call wrote'

  call model%release()
  restarts = -1
  call model%fit_restarts(restarts, ierr)
  if (ierr == GPR_SUCCESS) error stop 'released model reported restarts'
  if (restarts /= -1) error stop 'a refused fit_restarts wrote'

  do i = 0, n_restart_obs - 1
    restart_R(i * n_coords + 1:(i + 1) * n_coords) = &
        [0.0d0, 0.0d0, 0.0d0, 1.0d0 + 0.12d0 * i, 0.04d0 * i, 0.0d0]
    call gpr_lj_energy(restart_R(i * n_coords + 1:(i + 1) * n_coords), 2, &
        1.0d0, 1.0d0, restart_E(i + 1), &
        restart_G(i * n_coords + 1:(i + 1) * n_coords), ierr)
    if (ierr /= GPR_SUCCESS) error stop 'restart lj failed'
  end do
  config%max_iter = 15
  model = GPModel(GPR_MODEL_GP)
  call model%init(config, atoms, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'restart model init failed'
  call model%train_marginal_likelihood(restart_R, restart_E, restart_G, &
      n_restart_obs, n_coords, fit_report, ls, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'restart evidence fit failed'
  call model%fit_restarts(restarts, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'restart fit_restarts failed'
  if (restarts /= 1) error stop 'expected exactly one marginal-likelihood restart'
  if (fit_report%optimizer_iterations /= model%fit_iterations()) &
    error stop 'report and fit_iterations disagree after a restart'
  if (allocated(ls)) deallocate(ls)
  call model%release()
end program
