! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers
!
! Posterior-mean derivatives and harmonic prefactors (ABI 1.20) through the
! Fortran module, on a Lennard-Jones dimer whose one vibration is the
! stretch with k = 72 / r_min^2.

module prefactor_test_oracle
  use, intrinsic :: iso_c_binding
  use gpridge
  implicit none
  integer :: oracle_calls = 0
contains
  subroutine lj_oracle(n_coords, positions, energy, gradient, user_data) &
      bind(C)
    integer(c_int), value :: n_coords
    real(c_double), intent(in) :: positions(n_coords)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out) :: gradient(n_coords)
    type(c_ptr), value :: user_data
    oracle_calls = oracle_calls + 1
    call gpr_lj_energy(positions, n_coords / 3, 1.0d0, 1.0d0, energy, &
        gradient)
  end subroutine
end module prefactor_test_oracle

program prefactor_test
  use, intrinsic :: iso_c_binding
  use gpridge
  use prefactor_test_oracle
  implicit none

  integer, parameter :: n_obs = 7
  integer, parameter :: n_coords = 6
  real(c_double), parameter :: pi = 3.14159265358979323846d0

  type(AtomsConfig) :: atoms
  type(GPModel) :: model
  type(ModelConfig) :: config
  type(DerivativeOptions) :: strict
  type(DerivativeReport) :: report
  type(HTSTOptions) :: measured_options
  type(HTSTHalf) :: surrogate, measured, refined, half
  type(HTSTOptions) :: native_options, scaled_options
  type(HTSTHalf) :: scaled_minimum, native_saddle
  real(c_double) :: H_min3(9), H_sad3(9), x3(3)
  type(MinimizeConfig) :: minimize_config
  real(c_double) :: R(n_obs * n_coords), E(n_obs), G(n_obs * n_coords)
  real(c_double) :: x0(n_coords), far(n_coords), v(n_coords), e3(n_coords)
  real(c_double) :: H(n_coords * n_coords), short(n_coords), Hv(n_coords)
  real(c_double) :: residuals(6), A(n_coords * n_coords)
  real(c_double) :: var_E(1), var_G(n_coords), trace(1), cov(1)
  real(c_double) :: joint((n_coords + 1) * (n_coords + 1))
  real(c_double) :: frequencies(n_coords), r_final(n_coords), e_final
  real(c_double) :: E_new(1), G_new(n_coords), E_q(1), G_q(n_coords)
  real(c_double) :: H_exact(n_coords * n_coords), H_asym(n_coords * n_coords)
  real(c_double) :: r_min, k, analytic, ln_nu, dot, saved_std
  integer(c_int) :: flags(n_coords), saved_points
  logical :: converged
  integer :: i, j, ierr, stat, calls, n_before

  r_min = 2.0d0**(1.0d0 / 6.0d0)
  do i = 1, n_obs
    R((i - 1) * n_coords + 1:i * n_coords) = &
        [0.0d0, 0.0d0, 0.0d0, r_min + 0.03d0 * (i - 4), 0.01d0 * (i - 1), &
         0.0d0]
    call gpr_lj_energy(R((i - 1) * n_coords + 1:i * n_coords), 2, 1.0d0, &
        1.0d0, E(i), G((i - 1) * n_coords + 1:i * n_coords))
  end do

  atoms = AtomsConfig(2)
  model = GPModel(GPR_MODEL_GP)
  config%max_iter = 25
  config%report_level = 0
  call model%init(config, atoms, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'init failed'
  call model%train(R, E, G, n_obs, n_coords, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'train failed'

  x0 = [0.0d0, 0.0d0, 0.0d0, r_min, 0.0d0, 0.0d0]
  call model%mean_hessian_batch(x0, 1, n_coords, H, residuals=residuals, &
      report=report, ierr=ierr)
  if (ierr /= GPR_SUCCESS) error stop 'mean_hessian_batch failed'
  if (report%n_points /= 1) error stop 'report n_points'
  if (report%energy_unit /= GPR_ENERGY_UNIT_NATIVE) error stop 'unit tag'
  if (report%projected /= 0) error stop 'raw Hessian was projected'
  do i = 1, n_coords
    do j = 1, n_coords
      if (abs(H((i - 1) * n_coords + j) - H((j - 1) * n_coords + i)) > &
          1.0d-12 * maxval(abs(H))) error stop 'Hessian is not symmetric'
    end do
  end do
  if (maxval(residuals(1:3)) > 1.0d-9 * maxval(abs(H))) &
      error stop 'translation residual'

  ! A short buffer is refused before the library writes. The report from
  ! the successful call above must survive that refusal.
  saved_points = report%n_points
  saved_std = report%max_energy_std
  call model%mean_hessian_batch(x0, 1, n_coords, short, report=report, &
      ierr=ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short H_out status'
  if (report%n_points /= saved_points .or. &
      report%max_energy_std /= saved_std) &
      error stop 'a refused Hessian wiped the derivative report'

  v = [0.1d0, -0.2d0, 0.3d0, 0.7d0, -0.4d0, 0.2d0]
  call model%mean_hessian_action_batch(x0, 1, n_coords, v, 1, Hv, ierr=ierr)
  if (ierr /= GPR_SUCCESS) error stop 'mean_hessian_action_batch failed'
  do i = 1, n_coords
    dot = sum(H((i - 1) * n_coords + 1:i * n_coords) * v)
    if (abs(Hv(i) - dot) > 1.0d-12 * abs(dot) + 1.0d-12) &
        error stop 'Hessian action differs from H v'
  end do

  call model%posterior_variance_batch(x0, 1, n_coords, var_E, var_G, &
      ierr=ierr)
  if (ierr /= GPR_SUCCESS) error stop 'posterior_variance_batch failed'
  if (var_E(1) < 0.0d0 .or. any(var_G < 0.0d0)) error stop 'negative variance'

  call model%posterior_covariance_batch(x0, 1, n_coords, joint, ierr=ierr)
  if (ierr /= GPR_SUCCESS) error stop 'posterior_covariance_batch failed'
  do i = 1, n_coords + 1
    do j = 1, i - 1
      if (joint((i - 1) * (n_coords + 1) + j) /= &
          joint((j - 1) * (n_coords + 1) + i)) &
          error stop 'joint covariance is not symmetric'
    end do
  end do
  call model%posterior_covariance_batch(x0, 1, n_coords, &
      joint(1:size(joint) - 1), ierr=ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short cov_out status'

  A = 0.0d0
  A(3 * n_coords + 4) = 1.0d0
  e3 = 0.0d0
  e3(4) = 1.0d0
  call model%hessian_trace_variance(x0, 1, n_coords, A, trace, ierr=ierr)
  if (ierr /= GPR_SUCCESS) error stop 'hessian_trace_variance failed'
  call model%hessian_bilinear_covariance(x0, 1, n_coords, e3, 1, e3, 1, cov, &
      ierr=ierr)
  if (ierr /= GPR_SUCCESS) error stop 'hessian_bilinear_covariance failed'
  if (abs(cov(1) - trace(1)) > 1.0d-10 * cov(1)) &
      error stop 'bilinear and trace variances differ'

  strict = gpr_derivative_options_defaults()
  strict%max_energy_std = 1.0d-12
  far = [0.0d0, 0.0d0, 0.0d0, 3.0d0, 0.0d0, 0.0d0]
  call model%mean_hessian_batch(far, 1, n_coords, H, options=strict, &
      report=report, ierr=ierr)
  if (ierr /= GPR_ERR_OUT_OF_SUPPORT) error stop 'out-of-support status'
  if (report%max_energy_std <= 1.0d-12) error stop 'max_energy_std not reported'
  ! The same out-of-support call with ierr omitted must return here.
  call model%mean_hessian_batch(far, 1, n_coords, H, options=strict)
  if (ierr /= GPR_ERR_OUT_OF_SUPPORT) &
      error stop 'omitted ierr cleared the status'
  call model%mean_hessian_batch(x0, 1, n_coords, H, ierr=ierr)
  if (ierr /= GPR_SUCCESS) error stop 'second mean_hessian_batch failed'

  call gpr_htst_half_from_hessian(H, x0, GPR_HTST_MINIMUM, surrogate, &
      frequencies=frequencies, stat=stat)
  if (stat /= GPR_SUCCESS) error stop 'htst_half_from_hessian failed'
  if (surrogate%n_modes /= 1) error stop 'dimer has one mode'
  if (surrogate%n_projected /= 5) error stop 'dimer projects five modes'
  if (surrogate%source /= GPR_HTST_SOURCE_MEASURED) &
      error stop 'from_hessian source'

  k = 72.0d0 / (r_min * r_min)
  analytic = log(sqrt(2.0d0 * k) / (2.0d0 * pi))
  measured_options = gpr_htst_options_defaults()
  measured_options%mode = GPR_HTST_MEASURED
  oracle_calls = 0
  call gpr_htst_half(x0, GPR_HTST_MINIMUM, measured, oracle=lj_oracle, &
      options=measured_options, measured=flags, stat=stat)
  if (stat /= GPR_SUCCESS) error stop 'measured half failed'
  if (measured%oracle_calls /= 2 * n_coords) error stop 'measured calls'
  if (oracle_calls /= 2 * n_coords) error stop 'callback count'
  if (flags(1) /= 1) error stop 'measured stretch flag'
  ! Central differences with h = 1e-3 on the LJ well: O(h^2) truncation.
  if (abs(measured%ln_sum - analytic) > 1.0d-4) &
      error stop 'measured ln_sum differs from the analytic stretch'

  call gpr_htst_half(x0, GPR_HTST_MINIMUM, refined, model=model, &
      oracle=lj_oracle, stat=stat)
  if (stat /= GPR_SUCCESS) error stop 'refined half failed'
  if (refined%source /= GPR_HTST_SOURCE_REFINED) error stop 'refined source'
  if (abs(refined%ln_sum - analytic) > 1.0d-3) &
      error stop 'refined ln_sum differs from the analytic stretch'

  call gpr_htst_half(x0, GPR_HTST_MINIMUM, half, stat=stat)
  if (stat /= GPR_ERR_NULL_HANDLE) error stop 'refined half without a model'

  call gpr_htst_ln_prefactor(measured, refined, ln_nu, stat=stat)
  if (stat /= GPR_ERR_INVALID_ARG) error stop 'two minima are not a prefactor'

  ! Halves in different frequency units are not a prefactor.
  native_options = gpr_htst_options_defaults()
  native_options%project_translation = 0
  native_options%project_rotation = 0
  scaled_options = native_options
  scaled_options%omega_scale = GPR_HTST_OMEGA_EV_ANGSTROM_AMU
  x3 = [0.2d0, -0.1d0, 0.4d0]
  H_min3 = 0.0d0
  H_min3([1, 5, 9]) = [1.0d0, 3.0d0, 5.0d0]
  H_sad3 = H_min3
  H_sad3(1) = -2.0d0
  call gpr_htst_half_from_hessian(H_min3, x3, GPR_HTST_MINIMUM, &
      scaled_minimum, scaled_options, stat=stat)
  if (stat /= GPR_SUCCESS) error stop 'scaled minimum half failed'
  call gpr_htst_half_from_hessian(H_sad3, x3, GPR_HTST_SADDLE, &
      native_saddle, native_options, stat=stat)
  if (stat /= GPR_SUCCESS) error stop 'native saddle half failed'
  if (scaled_minimum%omega_scale /= GPR_HTST_OMEGA_EV_ANGSTROM_AMU) &
      error stop 'half omega_scale not recorded'
  call gpr_htst_ln_prefactor(scaled_minimum, native_saddle, ln_nu, stat=stat)
  if (stat /= GPR_ERR_UNIT_MISMATCH) error stop 'mixed omega_scale accepted'

  E_new = 0.0d0
  G_new = 0.0d0
  call gpr_lj_energy([0.0d0, 0.0d0, 0.0d0, r_min + 0.12d0, 0.0d0, 0.0d0], 2, &
      1.0d0, 1.0d0, E_new(1), G_new)
  call model%condition_fixed([0.0d0, 0.0d0, 0.0d0, r_min + 0.12d0, 0.0d0, &
      0.0d0], E_new, G_new, 1, x0, 1, n_coords, E_q, G_q, var_E, var_G, &
      report=report, ierr=ierr)
  if (ierr /= GPR_SUCCESS) error stop 'condition_fixed failed'
  if (model%n_observations() /= n_obs + 1) error stop 'row not appended'
  if (report%factor_appended < 0) error stop 'factor_appended not reported'

  call gpr_request_prefactor(stat=stat)
  if (stat /= GPR_SUCCESS) error stop 'request_prefactor failed'
  minimize_config%verbose = 0
  minimize_config%conv_tol = 1.0d-3
  r_final = 0.0d0
  call gpr_minimize(lj_oracle, [0.0d0, 0.0d0, 0.0d0, 1.2d0, 0.0d0, 0.0d0], &
      atoms, minimize_config, r_final, e_final, converged, calls, stat)
  if (stat /= GPR_SUCCESS) error stop 'gpr_minimize failed'
  call gpr_search_prefactor(GPR_HTST_REACTANT, half, frequencies, &
      n_coords=n_coords, stat=stat)
  if (stat /= GPR_SUCCESS) error stop 'search_prefactor failed'
  if (half%kind /= GPR_HTST_MINIMUM) error stop 'minimizer half kind'
  if (half%source /= GPR_HTST_SOURCE_SURROGATE) error stop 'search default'
  if (half%oracle_calls /= 0) error stop 'search default spent oracle calls'
  call gpr_search_prefactor(GPR_HTST_TRANSITION, half, stat=stat)
  if (stat /= GPR_ERR_UNSUPPORTED) error stop 'minimizer has no saddle half'

  ! Condition with exact Hessian (and fail-before on asymmetry).
  call gpr_lj_energy(x0, 2, 1.0d0, 1.0d0, E_new(1), G_new)
  H_exact = 0.0d0
  H_exact(1) = k
  H_exact(4) = -k
  H_exact(19) = -k
  H_exact(22) = k
  H_asym = H_exact
  H_asym(2) = 1.0d0
  n_before = model%n_observations()
  call model%condition_fixed(x0, E_new, G_new, 1, x0, 1, n_coords, E_q, G_q, &
      var_E, var_G, H_new=H_asym, ierr=ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'asymmetric H_new must fail'
  if (model%n_observations() /= n_before) error stop 'fail-before modified model'
  call model%condition_fixed_hessian(x0, E_new, G_new, 1, x0, 1, n_coords, &
      E_q, G_q, var_E, var_G, H_new=H_exact, ierr=ierr)
  if (ierr /= GPR_SUCCESS) error stop 'condition_fixed_hessian failed'
  if (model%n_observations() /= n_before + 1) error stop 'hessian row not added'
  call gpr_htst_half(x0, GPR_HTST_MINIMUM, half, model=model, stat=stat)
  if (stat /= GPR_SUCCESS) error stop 'conditioned htst_half failed'
  if (half%source /= GPR_HTST_SOURCE_CONDITIONED) &
      error stop 'conditioned source'
  if (half%oracle_calls /= 0) error stop 'conditioned half spent oracle calls'
  if (abs(half%ln_sum - analytic) > 1.0d-12) &
      error stop 'conditioned half differs from exact Hessian'

  print '(a)', 'fortran prefactor test passed'
end program prefactor_test
