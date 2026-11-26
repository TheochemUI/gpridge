! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers

! FESSurrogate on the double well F = (x^2 - 1)^2 + y^2, whose minima at
! (+-1, 0) are joined through an index-one saddle at the origin.
program free_energy_surrogate_test
  use, intrinsic :: iso_c_binding
  use gpr_optim
  implicit none

  type(FESSurrogate) :: fes, copy, strided
  type(FESConfig) :: config
  type(FESRateConfig) :: rate_config
  type(FESRateReport) :: report, again
  real(c_double) :: s(2, 35), F(35), F_noise(35)
  real(c_double) :: grad(2, 35), grad_noise(2, 35)
  logical :: present_rows(35)
  real(c_double) :: query(2, 2), mean(2), mean_grad(2, 2), var(2)
  real(c_double) :: path(2, 9), uphill(2, 3)
  real(c_double), parameter :: unit_diffusion(2) = 1.0_c_double
  real(c_double) :: weights(3), noise(3), long_noise(4)
  real(c_double) :: long_mean(3), long_grad(2, 3), long_var(3)
  real(c_double) :: wide_s(4, 70), wide_F(70), wide_query(3, 4), wide_mean(4)
  real(c_double) :: x, y
  integer :: i, j, k, stat
  character(len=256) :: message

  k = 0
  do i = 0, 6
    do j = 0, 4
      k = k + 1
      x = -1.5_c_double + 0.5_c_double * i
      y = -1.0_c_double + 0.5_c_double * j
      s(:, k) = [x, y]
      F(k) = well(x, y)
      grad(:, k) = [4.0_c_double * x * (x * x - 1.0_c_double), &
          2.0_c_double * y]
    end do
  end do
  F_noise = 1e-6_c_double
  grad_noise = 1e-6_c_double
  present_rows = .true.

  config = fes_config_defaults()
  if (config%struct_size /= c_sizeof(config)) error stop 'config struct_size'
  if (config%kernel /= GPR_BQ_KERNEL_SE .or. config%ard /= 0) &
      error stop 'config defaults'
  fes = FESSurrogate(2, fes_config=config)
  if (.not. fes%is_valid()) error stop 'create failed'
  if (fes%dimension() /= 2 .or. fes%n_observations() /= 0) &
      error stop 'fresh shape'

  message = ''
  call fes%predict(s(:, 1:1), mean(1:1), stat=stat, errmsg=message)
  if (stat /= GPR_ERR_NOT_TRAINED) error stop 'predict before train'

  call fes%train(s, F, F_noise, grad, grad_noise, present_rows, stat=stat, &
      errmsg=message)
  if (stat /= GPR_SUCCESS) error stop 'train failed'
  if (fes%n_observations() /= 35) error stop 'n_observations'
  call fes%train(s, F, F_noise, grad, stat=stat, errmsg=message)
  if (stat /= GPR_ERR_INVALID_ARG .or. fes%n_observations() /= 35) &
      error stop 'gradients without their noise and flags'

  ! Same number of entries as grad, stored in the other order.
  message = ''
  call fes%train(s, F, F_noise, transpose(grad), grad_noise, present_rows, &
      stat=stat, errmsg=message)
  if (stat /= GPR_ERR_INVALID_ARG .or. fes%n_observations() /= 35 .or. &
      index(message, 'grad_F needs the shape of s') == 0) &
      error stop 'transposed grad_F'
  message = ''
  call fes%train(s, F, F_noise, grad, transpose(grad_noise), present_rows, &
      stat=stat, errmsg=message)
  if (stat /= GPR_ERR_INVALID_ARG .or. fes%n_observations() /= 35 .or. &
      index(message, 'grad_noise_var needs the shape of s') == 0) &
      error stop 'transposed grad_noise_var'

  query(:, 1) = [-0.7_c_double, 0.2_c_double]
  query(:, 2) = [0.3_c_double, -0.4_c_double]
  call fes%predict(query, mean, mean_grad, var, stat=stat)
  if (stat /= GPR_SUCCESS) error stop 'predict failed'
  do i = 1, 2
    x = query(1, i)
    y = query(2, i)
    if (abs(mean(i) - well(x, y)) > 2e-2_c_double) error stop 'mean'
    if (abs(mean_grad(1, i) - 4.0_c_double * x * (x * x - 1.0_c_double)) &
        > 5e-2_c_double) error stop 'gradient x'
    if (abs(mean_grad(2, i) - 2.0_c_double * y) > 5e-2_c_double) &
        error stop 'gradient y'
    if (var(i) < 0.0_c_double .or. var(i) > 1e-3_c_double) &
        error stop 'variance'
  end do

  long_mean = -2.0_c_double
  long_grad = -2.0_c_double
  long_var = -2.0_c_double
  call fes%predict(query, long_mean, stat=stat)
  if (stat /= GPR_ERR_INVALID_ARG .or. any(long_mean /= -2.0_c_double)) &
      error stop 'mean longer than the queries'
  call fes%predict(query, mean, grad_F=long_grad, stat=stat)
  if (stat /= GPR_ERR_INVALID_ARG .or. any(long_grad /= -2.0_c_double)) &
      error stop 'gradient wider than the queries'
  call fes%predict(query, mean, var_F=long_var, stat=stat)
  if (stat /= GPR_ERR_INVALID_ARG .or. any(long_var /= -2.0_c_double)) &
      error stop 'variance longer than the queries'

  ! Strided sections of larger arrays train and predict like the
  ! contiguous arrays they select.
  wide_s = 9.0_c_double
  wide_s(2:3, 1:70:2) = s
  wide_F = 9.0_c_double
  wide_F(2:70:2) = F
  strided = FESSurrogate(2)
  call strided%train(wide_s(2:3, 1:70:2), wide_F(2:70:2), F_noise, grad, &
      grad_noise, present_rows, stat=stat)
  if (stat /= GPR_SUCCESS) error stop 'strided train'
  wide_query = 9.0_c_double
  wide_query(1:3:2, 1:4:2) = query
  wide_mean = 9.0_c_double
  call strided%predict(wide_query(1:3:2, 1:4:2), wide_mean(2:4:2), stat=stat)
  if (stat /= GPR_SUCCESS) error stop 'strided predict'
  copy = FESSurrogate(2)
  call copy%train(s, F, F_noise, grad, grad_noise, present_rows, stat=stat)
  call copy%predict(query, mean, stat=stat)
  if (any(wide_mean(2:4:2) /= mean)) error stop 'strided sections differ'
  if (wide_mean(1) /= 9.0_c_double .or. wide_mean(3) /= 9.0_c_double) &
      error stop 'strided predict wrote between the elements'
  call copy%release()
  call strided%release()

  call fes%train(s, F, F_noise, grad, stat=stat, errmsg=message)
  if (stat /= GPR_ERR_INVALID_ARG) error stop 'partial gradient trio'
  if (fes%n_observations() /= 35) error stop 'failed train kept the model'

  do i = 1, 9
    path(:, i) = [-1.0_c_double + 0.25_c_double * (i - 1), 0.0_c_double]
  end do
  rate_config = fes_rate_config_defaults()
  if (rate_config%posterior_samples /= 2048) error stop 'rate defaults'
  rate_config%posterior_samples = 256
  rate_config%seed = 17_c_int64_t
  rate_config%beta = 4.0_c_double
  call fes%rate_path(path, 1, 9, unit_diffusion, rate_config, report, &
      stat=stat, errmsg=message)
  if (stat /= GPR_SUCCESS) error stop 'rate failed'
  if (report%samples_requested /= 256) error stop 'samples requested'
  if (report%samples_accepted < 231) error stop 'samples accepted'
  if (abs(report%barrier_mean - 1.0_c_double) > 0.05_c_double) &
      error stop 'barrier'
  if (.not. (report%rate_lower <= report%rate_mean .and. &
      report%rate_mean <= report%rate_upper)) error stop 'rate interval'
  if (report%saddle_gradient_norm > rate_config%saddle_tolerance) &
      error stop 'saddle gradient'
  call fes%rate_path(path, 1, 9, unit_diffusion, rate_config, again, &
      stat=stat)
  if (stat /= GPR_SUCCESS .or. again%rate_mean /= report%rate_mean) &
      error stop 'seeded rate is not reproducible'

  uphill(:, 1) = [-1.0_c_double, 0.0_c_double]
  uphill(:, 2) = [-1.0_c_double, 0.4_c_double]
  uphill(:, 3) = [-1.0_c_double, 0.8_c_double]
  again%rate_mean = -1.0_c_double
  call fes%rate_path(uphill, 1, 3, unit_diffusion, rate_config, again, &
      stat=stat)
  if (stat /= GPR_ERR_NOT_CONVERGED) error stop 'path without a saddle'
  if (again%rate_mean /= -1.0_c_double) error stop 'failed rate wrote'
  call fes%rate_path(path, 0, 9, unit_diffusion, rate_config, again, &
      stat=stat)
  if (stat /= GPR_ERR_INVALID_ARG) error stop 'index out of range'
  call fes%rate_path(path, 1, 9, [1.0_c_double], rate_config, again, &
      stat=stat)
  if (stat /= GPR_ERR_INVALID_ARG) error stop 'one diffusion per coordinate'

  copy = fes
  call fes%release()
  if (fes%is_valid()) error stop 'release'
  if (copy%n_observations() /= 35) error stop 'shared handle survives'

  weights = [2.0_c_double, 1.0_c_double, 0.5_c_double]
  call fes_noise_from_weights(weights, 0.01_c_double, 0.5_c_double, noise, &
      stat=stat)
  if (stat /= GPR_SUCCESS) error stop 'noise from weights'
  if (abs(noise(2) - 0.02_c_double) > 1e-15_c_double .or. &
      abs(noise(3) - 0.02_c_double) > 1e-15_c_double) &
      error stop 'noise values'
  weights(2) = -1.0_c_double
  noise = -3.0_c_double
  call fes_noise_from_weights(weights, 0.01_c_double, 0.5_c_double, noise, &
      stat=stat)
  if (stat /= GPR_ERR_INVALID_ARG .or. any(noise /= -3.0_c_double)) &
      error stop 'invalid weights'
  weights(2) = 1.0_c_double
  long_noise = -3.0_c_double
  call fes_noise_from_weights(weights, 0.01_c_double, 0.5_c_double, &
      long_noise, stat=stat)
  if (stat /= GPR_ERR_INVALID_ARG .or. any(long_noise /= -3.0_c_double)) &
      error stop 'noise longer than the weights'

  fes = FESSurrogate(0, stat=stat)
  if (stat /= GPR_ERR_INVALID_ARG .or. fes%is_valid()) &
      error stop 'dimension zero'

  fes = FESSurrogate(2, grad_noise_var=[1e-4_c_double, 1e-4_c_double, &
      1e-4_c_double], stat=stat)
  if (stat /= GPR_ERR_INVALID_ARG .or. fes%is_valid()) &
      error stop 'gradient noise of the wrong length'
  fes = FESSurrogate(2, grad_noise_var=[1e-6_c_double, 1e2_c_double], &
      stat=stat)
  if (stat /= GPR_SUCCESS) error stop 'create with gradient noise'
  call fes%train(s, F, F_noise, grad, grad_noise, present_rows, stat=stat)
  if (stat /= GPR_SUCCESS) error stop 'train with gradient noise'
  query(:, 1) = [0.3_c_double, 0.55_c_double]
  call fes%predict(query(:, 1:1), mean(1:1), stat=stat)
  copy = FESSurrogate(2)
  call copy%train(s, F, F_noise, grad, grad_noise, present_rows, stat=stat)
  call copy%predict(query(:, 1:1), mean(2:2), stat=stat)
  if (stat /= GPR_SUCCESS .or. mean(1) == mean(2)) &
      error stop 'gradient noise has no effect'

contains

  pure function well(x, y) result(value)
    real(c_double), intent(in) :: x, y
    real(c_double) :: value
    value = (x * x - 1.0_c_double)**2 + y * y
  end function

end program free_energy_surrogate_test
