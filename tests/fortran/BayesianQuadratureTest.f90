! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers

program bayesian_quadrature_test
  use, intrinsic :: iso_c_binding
  use, intrinsic :: ieee_arithmetic, only: ieee_is_nan
  use gpr_optim
  implicit none

  type(BQConfig) :: config
  type(c_ptr) :: bq
  integer(c_int) :: status
  integer(c_int) :: basis
  real(c_double) :: points(5), values(5), noise(5), sampling_noise(5)
  real(c_double) :: lower(1), upper(1), limits(4)
  real(c_double) :: integral_mean, integral_variance, measure_mass, empty(1)
  real(c_double) :: draws(12)
  real(c_double), parameter :: tolerance = 1e-13_c_double
  real(c_double), parameter :: reference_draws(12) = [ &
      0.0015018204749450155_c_double, 0.056249355804102341_c_double, &
      0.15800544728856231_c_double, 0.33069476794457892_c_double, &
      0.0060328459035203837_c_double, 0.052563530677181176_c_double, &
      0.20073496803741442_c_double, 0.38084153886485039_c_double, &
      0.0083188226043919046_c_double, 0.047020890768919618_c_double, &
      0.16575933019432729_c_double, 0.30772893288564629_c_double]
  type(BQUncertainty) :: uncertainty

  points = [0.0_c_double, 0.2_c_double, 0.5_c_double, 0.75_c_double, 1.0_c_double]
  values = points**2
  noise = [1e-6_c_double, 2e-6_c_double, 4e-6_c_double, 8e-6_c_double, 16e-6_c_double]
  lower = 0.0_c_double
  upper = 1.0_c_double
  limits = [0.2_c_double, 0.5_c_double, 0.8_c_double, 1.0_c_double]

  config = c_gpr_bq_config_defaults()
  bq = c_gpr_bq_create(config)
  if (.not. c_associated(bq)) error stop "BQ creation failed"
  status = c_gpr_bq_train_checked( &
      bq, points, size(points, kind=c_size_t), values, &
      size(values, kind=c_size_t), noise, size(noise, kind=c_size_t), &
      5_c_int, 1_c_int)
  if (status /= GPR_SUCCESS) error stop "BQ training failed"
  status = c_gpr_bq_set_basis(bq, GPR_BQ_BASIS_CONSTANT)
  if (status /= GPR_SUCCESS) error stop "BQ basis setter failed"
  status = c_gpr_bq_get_basis(bq, basis)
  if (status /= GPR_SUCCESS .or. basis /= GPR_BQ_BASIS_CONSTANT) &
      error stop "BQ basis getter failed"
  status = c_gpr_bq_integrate_checked( &
      bq, lower, 1_c_size_t, upper, 1_c_size_t, 1_c_int, &
      integral_mean, integral_variance)
  if (status /= GPR_SUCCESS) error stop "BQ integration failed"
  if (abs(integral_mean - 0.3357620041489735_c_double) > tolerance) &
      error stop "BQ integral mean differs from the C reference"
  if (abs(integral_variance - 6.6371206824763728e-5_c_double) > tolerance) &
      error stop "BQ integral variance differs from the C reference"
  empty = 0.0_c_double
  status = c_gpr_bq_integrate_measure_checked( &
      bq, GPR_BQ_MEASURE_LEBESGUE_BOX, lower, 1_c_size_t, upper, &
      1_c_size_t, empty, 0_c_size_t, empty, 0_c_size_t, 1_c_int, &
      integral_mean, integral_variance, measure_mass)
  if (status /= GPR_SUCCESS .or. abs(measure_mass - 1.0_c_double) > 1e-15_c_double) &
      error stop "BQ measure integration failed"
  status = c_gpr_bq_integrate_uncertainty_checked( &
      bq, GPR_BQ_MEASURE_LEBESGUE_BOX, lower, 1_c_size_t, upper, &
      1_c_size_t, empty, 0_c_size_t, empty, 0_c_size_t, 1_c_int, uncertainty)
  if (status /= GPR_SUCCESS) error stop "BQ uncertainty report failed"
  ! A draw comes from one quadrature model, whose integral covariance cancels
  ! to about five digits at the noise above; at a thousand times the noise the
  ! draws agree across SIMD baselines.
  sampling_noise = [1e-3_c_double, 2e-3_c_double, 4e-3_c_double, 8e-3_c_double, &
      16e-3_c_double]
  status = c_gpr_bq_train_checked( &
      bq, points, size(points, kind=c_size_t), values, &
      size(values, kind=c_size_t), sampling_noise, &
      size(sampling_noise, kind=c_size_t), 5_c_int, 1_c_int)
  if (status /= GPR_SUCCESS) error stop "BQ retraining failed"
  status = c_gpr_bq_sample_cumulative_checked( &
      bq, lower, 1_c_size_t, limits, size(limits, kind=c_size_t), &
      4_c_int, 1_c_int, 3_c_int, int(z'5eed', c_int64_t), draws, &
      size(draws, kind=c_size_t))
  if (status /= GPR_SUCCESS) error stop "BQ cumulative sampling failed"
  if (size(draws) /= 12) error stop "BQ sample shape is not 3 by 4"
  if (any(ieee_is_nan(draws))) error stop "BQ samples contain NaN"
  if (maxval(abs(draws - reference_draws)) > tolerance) &
      error stop "BQ samples differ from the C reference"

  call c_gpr_bq_destroy(bq)
end program bayesian_quadrature_test
