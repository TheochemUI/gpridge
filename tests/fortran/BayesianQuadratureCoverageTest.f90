! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers
!
! Every gpr_bq_* function is called with a closed-form value. The scenario is
! one noiseless observation (x0 = 0.3, y = 1.5) of a squared-exponential
! process with signal variance 2 and length scale 0.5 and no mean basis. The
! same constants are pinned in the C, C++, Python, Rust, R and Julia tests.

program bayesian_quadrature_coverage_test
  use, intrinsic :: iso_c_binding
  use gpr_optim
  implicit none

  real(c_double), parameter :: closed_form = 1.0e-10_c_double
  integer(c_size_t), parameter :: one = 1_c_size_t
  type(c_ptr) :: bq, boxed, ard, shared, constant_bq, affine, append_bq, pick_bq
  type(BQConfig) :: config
  real(c_double) :: mean(1), var(1), z(1), omega, out(1), empty(1), scalar
  real(c_double) :: lower(1), upper(1)
  integer(c_int) :: status, basis

  empty = 0.0_c_double
  lower = 0.0_c_double
  upper = 1.0_c_double

  ! Handle queries and rejected configurations.
  config = scenario_config()
  config%dimension = 3_c_int
  config%ard = 1_c_int
  ard = c_gpr_bq_create(config)
  call require(c_associated(ard), "ARD handle")
  call require(c_gpr_bq_dimension(ard) == 3, "dimension")
  call require(c_gpr_bq_n_lengthscales(ard) == 3, "ARD length scale count")
  call require(c_gpr_bq_n_observations(ard) == 0, "empty observation count")
  config%ard = 0_c_int
  shared = c_gpr_bq_create(config)
  call require(c_gpr_bq_n_lengthscales(shared) == 1, "shared length scale count")
  call c_gpr_bq_destroy(shared)
  call c_gpr_bq_destroy(ard)
  config%dimension = 0_c_int
  call require(.not. c_associated(c_gpr_bq_create(config)), "dimension zero is rejected")

  ! Prediction, kernel mean and double integral.
  bq = scenario()
  call predict_at(bq, 0.3_c_double, mean, var)
  call near(mean(1), 1.5_c_double, "prediction at x0")
  call near(var(1), 0.0_c_double, "variance at x0")
  call predict_at(bq, 0.8_c_double, mean, var)
  call near(mean(1), 0.9097959895689501_c_double, "mean at 0.8")
  call near(var(1), 1.2642411176571153_c_double, "variance at 0.8")
  status = c_gpr_bq_kernel_mean_checked(bq, lower, one, upper, one, &
      [0.3_c_double], one, 1_c_int, 1_c_int, z, one)
  call require(status == GPR_SUCCESS, "kernel mean")
  call near(z(1), 1.6167507298728494_c_double, "kernel mean value")
  status = c_gpr_bq_kernel_double_integral_checked(bq, lower, one, upper, &
      one, 1_c_int, omega)
  call require(status == GPR_SUCCESS, "kernel double integral")
  call near(omega, 1.527911309881829_c_double, "double integral value")

  ! Getters and setters.
  status = c_gpr_bq_get_magn_sigma2(bq, scalar)
  call require(status == GPR_SUCCESS, "signal getter")
  call exact(scalar, 2.0_c_double, "signal value")
  status = c_gpr_bq_get_extra_sigma2(bq, scalar)
  call require(status == GPR_SUCCESS, "extra getter")
  call exact(scalar, 0.0_c_double, "extra value")
  status = c_gpr_bq_get_lengthscales_checked(bq, out, one)
  call require(status == GPR_SUCCESS, "scale getter")
  call exact(out(1), 0.5_c_double, "scale value")
  status = c_gpr_bq_set_lengthscales_checked(bq, [0.25_c_double], one)
  call require(status == GPR_SUCCESS, "scale setter")
  status = c_gpr_bq_get_lengthscales_checked(bq, out, one)
  call exact(out(1), 0.25_c_double, "scale after setter")
  status = c_gpr_bq_get_magn_sigma2(bq, scalar)
  call exact(scalar, 2.0_c_double, "signal kept by the scale setter")
  call predict_at(bq, 0.8_c_double, mean, var)
  call near(mean(1), 0.20300292485491905_c_double, "mean with narrow scale")
  status = c_gpr_bq_set_magn_sigma2(bq, 3.0_c_double)
  call require(status == GPR_SUCCESS, "signal setter")
  status = c_gpr_bq_get_lengthscales_checked(bq, out, one)
  call exact(out(1), 0.25_c_double, "scale kept by the signal setter")
  call predict_at(bq, 0.8_c_double, mean, var)
  call near(var(1), 2.9450530833337973_c_double, "variance with signal three")
  status = c_gpr_bq_set_extra_sigma2(bq, 0.5_c_double)
  call require(status == GPR_SUCCESS, "extra setter")
  status = c_gpr_bq_get_extra_sigma2(bq, scalar)
  call exact(scalar, 0.5_c_double, "extra after setter")
  call predict_at(bq, 0.3_c_double, mean, var)
  call near(mean(1), 1.2857142857142858_c_double, "mean with extra noise")
  call near(var(1), 0.4285714285714284_c_double, "variance with extra noise")
  call require(c_gpr_bq_set_lengthscales_checked(bq, [-1.0_c_double], one) &
      == GPR_ERR_INVALID_ARG, "negative scale")
  call require(c_gpr_bq_set_magn_sigma2(bq, 0.0_c_double) == GPR_ERR_INVALID_ARG, &
      "zero signal")
  call require(c_gpr_bq_set_extra_sigma2(bq, -0.5_c_double) == GPR_ERR_INVALID_ARG, &
      "negative extra")
  status = c_gpr_bq_get_magn_sigma2(bq, scalar)
  call exact(scalar, 3.0_c_double, "signal kept after rejections")

  ! Reset.
  call require(c_gpr_bq_n_observations(bq) == 1, "observation before reset")
  config = scenario_config()
  config%dimension = 2_c_int
  config%ard = 1_c_int
  call require(c_gpr_bq_reset(bq, config) == GPR_SUCCESS, "reset")
  call require(c_gpr_bq_n_observations(bq) == 0, "observations dropped")
  call require(c_gpr_bq_dimension(bq) == 2, "dimension after reset")
  call require(c_gpr_bq_n_lengthscales(bq) == 2, "scales after reset")
  call require(c_gpr_bq_integrate_checked(bq, [0.0_c_double, 0.0_c_double], &
      2_c_size_t, [1.0_c_double, 1.0_c_double], 2_c_size_t, 2_c_int, mean(1), &
      var(1)) == GPR_ERR_NOT_TRAINED, "untrained integral")
  config%dimension = 0_c_int
  call require(c_gpr_bq_reset(bq, config) == GPR_ERR_INVALID_ARG, "reset rejects")
  call require(c_gpr_bq_dimension(bq) == 2, "dimension kept after rejection")
  call c_gpr_bq_destroy(bq)

  ! Basis round trip.
  bq = scenario()
  status = c_gpr_bq_get_basis(bq, basis)
  call require(status == GPR_SUCCESS .and. basis == GPR_BQ_BASIS_FOLLOW_CONFIG, &
      "basis follows the configuration")
  status = c_gpr_bq_set_basis(bq, GPR_BQ_BASIS_CONSTANT)
  status = c_gpr_bq_get_basis(bq, basis)
  call require(basis == GPR_BQ_BASIS_CONSTANT, "constant basis")
  status = c_gpr_bq_set_basis(bq, GPR_BQ_BASIS_NONE)
  status = c_gpr_bq_get_basis(bq, basis)
  call require(basis == GPR_BQ_BASIS_NONE, "no basis")
  status = c_gpr_bq_set_basis(bq, GPR_BQ_BASIS_FOLLOW_CONFIG)
  status = c_gpr_bq_get_basis(bq, basis)
  call require(basis == GPR_BQ_BASIS_FOLLOW_CONFIG, "follow configuration again")
  call require(c_gpr_bq_set_basis(bq, GPR_BQ_BASIS_AFFINE) == GPR_ERR_INVALID_ARG, &
      "one observation cannot fix an affine basis")
  call c_gpr_bq_destroy(bq)

  ! Measures with the constant and affine bases.
  config = scenario_config()
  config%use_prior_mean = 1_c_int
  constant_bq = c_gpr_bq_create(config)
  status = c_gpr_bq_train_checked(constant_bq, [0.2_c_double, 0.5_c_double, &
      0.8_c_double], 3_c_size_t, [3.7_c_double, 3.7_c_double, 3.7_c_double], &
      3_c_size_t, [0.0_c_double, 0.0_c_double, 0.0_c_double], 3_c_size_t, &
      3_c_int, 1_c_int)
  call require(status == GPR_SUCCESS, "constant training")
  call check_constant_measures(constant_bq)
  call c_gpr_bq_destroy(constant_bq)

  config = scenario_config()
  affine = c_gpr_bq_create(config)
  call require(c_gpr_bq_set_basis(affine, GPR_BQ_BASIS_AFFINE) == GPR_SUCCESS, &
      "affine basis")
  status = c_gpr_bq_train_checked(affine, [0.1_c_double, 0.4_c_double, &
      0.9_c_double], 3_c_size_t, [1.3_c_double, 1.9_c_double, 2.9_c_double], &
      3_c_size_t, [0.0_c_double, 0.0_c_double, 0.0_c_double], 3_c_size_t, &
      3_c_int, 1_c_int)
  call require(status == GPR_SUCCESS, "affine training")
  status = c_gpr_bq_integrate_measure_checked(affine, GPR_BQ_MEASURE_GAUSSIAN, &
      lower, one, upper, one, [0.5_c_double], one, [0.04_c_double], one, &
      1_c_int, mean(1), var(1), out(1))
  call require(status == GPR_SUCCESS, "affine Gaussian measure")
  call require(abs(mean(1) - 2.1_c_double) < 1.0e-12_c_double, "affine integral")
  call c_gpr_bq_destroy(affine)

  ! Append and fit.
  config = scenario_config()
  config%magn_sigma2 = 1.0_c_double
  config%lengthscale = 0.4_c_double
  append_bq = c_gpr_bq_create(config)
  status = c_gpr_bq_train_checked(append_bq, [0.0_c_double, 0.3_c_double, &
      0.6_c_double], 3_c_size_t, [0.0_c_double, 0.09_c_double, 0.36_c_double], &
      3_c_size_t, [1.0e-8_c_double, 1.0e-8_c_double, 1.0e-8_c_double], &
      3_c_size_t, 3_c_int, 1_c_int)
  call require(status == GPR_SUCCESS, "append base training")
  status = c_gpr_bq_append_checked(append_bq, [0.9_c_double, 1.0_c_double], &
      2_c_size_t, [0.81_c_double, 1.0_c_double], 2_c_size_t, &
      [1.0e-8_c_double, 1.0e-8_c_double], 2_c_size_t, 2_c_int, 1_c_int, 0_c_int)
  call require(status == GPR_SUCCESS, "append")
  call require(c_gpr_bq_n_observations(append_bq) == 5, "appended count")
  call check_fit(append_bq)
  call c_gpr_bq_destroy(append_bq)

  ! Explicit box kept for later rows.
  config = scenario_config()
  config%use_prior_mean = 1_c_int
  boxed = c_gpr_bq_create(config)
  status = c_gpr_bq_train_bounded_checked(boxed, [0.2_c_double, 0.5_c_double, &
      0.8_c_double], 3_c_size_t, [3.7_c_double, 3.7_c_double, 3.7_c_double], &
      3_c_size_t, [0.0_c_double, 0.0_c_double, 0.0_c_double], 3_c_size_t, &
      lower, one, [2.0_c_double], one, 3_c_int, 1_c_int)
  call require(status == GPR_SUCCESS, "bounded training")
  call require(c_gpr_bq_n_observations(boxed) == 3, "bounded observation count")
  status = c_gpr_bq_integrate_checked(boxed, lower, one, [2.0_c_double], one, &
      1_c_int, mean(1), var(1))
  call require(status == GPR_SUCCESS .and. &
      abs(mean(1) - 7.4_c_double) < 1.0e-12_c_double, "bounded integral")
  status = c_gpr_bq_append_checked(boxed, [2.5_c_double], one, [3.7_c_double], &
      one, [0.0_c_double], one, 1_c_int, 1_c_int, 0_c_int)
  call require(status == GPR_ERR_INVALID_ARG, "row outside the stored box")
  call require(c_gpr_bq_n_observations(boxed) == 3, "box rejection keeps rows")
  call c_gpr_bq_destroy(boxed)

  ! Batch selection.
  config = scenario_config()
  config%use_prior_mean = 1_c_int
  pick_bq = c_gpr_bq_create(config)
  status = c_gpr_bq_train_checked(pick_bq, [0.1_c_double, 0.9_c_double], &
      2_c_size_t, [0.2_c_double, 0.4_c_double], 2_c_size_t, &
      [1.0e-6_c_double, 1.0e-6_c_double], 2_c_size_t, 2_c_int, 1_c_int)
  call require(status == GPR_SUCCESS, "selection training")
  call check_selection(pick_bq)
  call c_gpr_bq_destroy(pick_bq)

  ! Reports, cumulative integrals and calibration.
  config = scenario_config()
  config%use_prior_mean = 1_c_int
  bq = c_gpr_bq_create(config)
  status = c_gpr_bq_train_checked(bq, [0.0_c_double, 0.25_c_double, &
      0.5_c_double, 0.75_c_double, 1.0_c_double], 5_c_size_t, &
      [-0.6_c_double, -0.1_c_double, 0.4_c_double, 0.9_c_double, &
      1.4_c_double], 5_c_size_t, [0.0_c_double, 1.0e-4_c_double, &
      2.0e-4_c_double, 1.0e-4_c_double, 0.0_c_double], 5_c_size_t, 5_c_int, &
      1_c_int)
  call require(status == GPR_SUCCESS, "reference training")
  call check_reports(bq)
  call c_gpr_bq_destroy(bq)

contains

  function scenario_config() result(config)
    type(BQConfig) :: config
    config = c_gpr_bq_config_defaults()
    config%dimension = 1_c_int
    config%kernel = GPR_BQ_KERNEL_SE
    config%hyper_mode = GPR_BQ_HYPER_FIXED
    config%magn_sigma2 = 2.0_c_double
    config%lengthscale = 0.5_c_double
    config%use_prior_mean = 0_c_int
  end function

  function scenario() result(handle)
    type(c_ptr) :: handle
    type(BQConfig) :: cfg
    integer(c_int) :: s
    cfg = scenario_config()
    handle = c_gpr_bq_create(cfg)
    s = c_gpr_bq_train_checked(handle, [0.3_c_double], one, [1.5_c_double], &
        one, [0.0_c_double], one, 1_c_int, 1_c_int)
    call require(s == GPR_SUCCESS, "scenario training")
  end function

  subroutine predict_at(handle, query, m, v)
    type(c_ptr), intent(in) :: handle
    real(c_double), intent(in) :: query
    real(c_double), intent(out) :: m(1), v(1)
    integer(c_int) :: s
    s = c_gpr_bq_predict_batch_checked(handle, [query], one, m, one, v, one, &
        1_c_int, 1_c_int)
    call require(s == GPR_SUCCESS, "prediction call")
  end subroutine

  subroutine check_constant_measures(handle)
    type(c_ptr), intent(in) :: handle
    type(BQUncertainty) :: uncertainty
    real(c_double) :: m, v, mass, lo(1), hi(1)
    integer(c_int) :: s
    lo = 0.0_c_double
    hi = 2.0_c_double
    s = c_gpr_bq_integrate_measure_checked(handle, GPR_BQ_MEASURE_GAUSSIAN, &
        lo, one, hi, one, [0.4_c_double], one, [0.09_c_double], one, 1_c_int, &
        m, v, mass)
    call require(s == GPR_SUCCESS .and. abs(m - 3.7_c_double) < 1.0e-12_c_double, &
        "Gaussian constant")
    call exact(mass, 1.0_c_double, "Gaussian mass")
    s = c_gpr_bq_integrate_measure_checked(handle, GPR_BQ_MEASURE_LEBESGUE_BOX, &
        lo, one, hi, one, empty, 0_c_size_t, empty, 0_c_size_t, 1_c_int, m, v, &
        mass)
    call require(s == GPR_SUCCESS .and. abs(m - 7.4_c_double) < 1.0e-12_c_double, &
        "Lebesgue constant")
    call exact(mass, 2.0_c_double, "Lebesgue mass")
    s = c_gpr_bq_integrate_measure_checked(handle, GPR_BQ_MEASURE_UNIFORM_BOX, &
        lo, one, hi, one, empty, 0_c_size_t, empty, 0_c_size_t, 1_c_int, m, v, &
        mass)
    call require(s == GPR_SUCCESS .and. abs(m - 3.7_c_double) < 1.0e-12_c_double, &
        "uniform constant")
    s = c_gpr_bq_integrate_uncertainty_checked(handle, GPR_BQ_MEASURE_GAUSSIAN, &
        lo, one, hi, one, [0.4_c_double], one, [0.09_c_double], one, 1_c_int, &
        uncertainty)
    call require(s == GPR_SUCCESS .and. &
        abs(uncertainty%mean - 3.7_c_double) < 1.0e-12_c_double, &
        "Gaussian uncertainty")
    call exact(uncertainty%measure_mass, 1.0_c_double, "uncertainty mass")
  end subroutine

  subroutine check_fit(handle)
    type(c_ptr), intent(in) :: handle
    type(BQFitReport) :: report
    real(c_double) :: fitted(1), stored(1), signal, m(1), v(1)
    integer(c_int) :: s
    s = c_gpr_bq_get_lengthscales_checked(handle, stored, one)
    call exact(stored(1), 0.4_c_double, "append kept the scale")
    call predict_at(handle, 1.0_c_double, m, v)
    call require(abs(m(1) - 1.0_c_double) < 1.0e-5_c_double, "appended point")
    s = c_gpr_bq_fit_hyperparameters_checked(handle, GPR_BQ_HYPER_ML, report, &
        fitted, one)
    call require(s == GPR_SUCCESS .and. report%n_lengthscales == 1, "fit")
    call require(report%failed_trials == 0, "an ordinary fit has no failed trials")
    s = c_gpr_bq_get_lengthscales_checked(handle, stored, one)
    call exact(fitted(1), stored(1), "fit scale stored")
    s = c_gpr_bq_get_magn_sigma2(handle, signal)
    call exact(report%signal_variance, signal, "fit signal stored")
  end subroutine

  subroutine check_selection(handle)
    type(c_ptr), intent(in) :: handle
    real(c_double) :: candidates(4), reductions(4), steps(2), lo(1), hi(1), cn(4)
    integer(c_int) :: selected(2), s, best, i
    candidates = [0.15_c_double, 0.5_c_double, 0.52_c_double, 0.95_c_double]
    lo = 0.0_c_double
    hi = 1.0_c_double
    cn = 1.0e-6_c_double
    s = c_gpr_bq_candidate_variance_reduction_checked(handle, lo, one, hi, &
        one, candidates, 4_c_size_t, cn, 4_c_size_t, 4_c_int, 1_c_int, &
        reductions, 4_c_size_t)
    call require(s == GPR_SUCCESS, "candidate reductions")
    s = c_gpr_bq_select_batch_candidates_checked(handle, lo, one, hi, one, &
        candidates, 4_c_size_t, cn, 4_c_size_t, 4_c_int, 1_c_int, 2_c_int, &
        selected, 2_c_size_t, steps, 2_c_size_t)
    call require(s == GPR_SUCCESS, "batch selection")
    best = 0
    do i = 1, 3
      if (reductions(i + 1) > reductions(best + 1)) best = i
    end do
    call require(selected(1) == best, "first selection is the best candidate")
    call require(abs(steps(1) - reductions(best + 1)) < 1.0e-12_c_double, &
        "first step reduction")
    call require(selected(2) /= selected(1), "second selection differs")
  end subroutine

  subroutine check_reports(handle)
    type(c_ptr), intent(in) :: handle
    type(BQIntegralReport) :: report
    type(CalibrationReport) :: summary
    type(BQLooReport) :: loo
    real(c_double) :: m, v, lo(1), hi(1), limits(3), means(3), cov(9), draws(12)
    real(c_double) :: again(12), scores(5)
    integer(c_int) :: s
    lo = 0.0_c_double
    hi = 1.0_c_double
    limits = [0.25_c_double, 0.75_c_double, 1.0_c_double]
    s = c_gpr_bq_integrate_checked(handle, lo, one, hi, one, 1_c_int, m, v)
    call require(s == GPR_SUCCESS, "integral")
    s = c_gpr_bq_integrate_report_checked(handle, lo, one, hi, one, 1_c_int, &
        report)
    call require(s == GPR_SUCCESS, "integral report")
    call exact(report%mean, m, "report mean")
    s = c_gpr_bq_integrate_cumulative_checked(handle, lo, one, limits, 3_c_size_t, &
        3_c_int, 1_c_int, means, 3_c_size_t, cov, 9_c_size_t)
    call require(s == GPR_SUCCESS, "cumulative integral")
    call require(abs(cov(9) - v) < 1.0e-10_c_double, "cumulative diagonal")
    s = c_gpr_bq_sample_cumulative_checked(handle, lo, one, limits, 3_c_size_t, &
        3_c_int, 1_c_int, 4_c_int, 7_c_int64_t, draws, 12_c_size_t)
    call require(s == GPR_SUCCESS, "sampling")
    s = c_gpr_bq_sample_cumulative_checked(handle, lo, one, limits, 3_c_size_t, &
        3_c_int, 1_c_int, 4_c_int, 7_c_int64_t, again, 12_c_size_t)
    call require(maxval(abs(draws - again)) <= 0.0_c_double, "seeded sampling repeats")
    s = c_gpr_bq_calibrate_loo_checked(handle, 0.9_c_double, summary)
    call require(s == GPR_SUCCESS .and. summary%components == 5_c_size_t, &
        "LOO summary")
    s = c_gpr_bq_calibrate_loo_scores_checked(handle, 0.9_c_double, loo, scores, &
        5_c_size_t)
    call require(s == GPR_SUCCESS .and. loo%z_score_count == 5_c_size_t, &
        "LOO scores")
  end subroutine

  subroutine require(condition, message)
    logical, intent(in) :: condition
    character(len=*), intent(in) :: message
    if (.not. condition) then
      print '(a)', "FAILED: " // message
      error stop 1
    end if
  end subroutine

  subroutine exact(actual, expected, message)
    real(c_double), intent(in) :: actual, expected
    character(len=*), intent(in) :: message
    call require(abs(actual - expected) <= 0.0_c_double, message)
  end subroutine

  subroutine near(actual, expected, message)
    real(c_double), intent(in) :: actual, expected
    character(len=*), intent(in) :: message
    call require(abs(actual - expected) <= closed_form, message)
  end subroutine

end program bayesian_quadrature_coverage_test
