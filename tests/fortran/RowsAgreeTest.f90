! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers
!
! The evidence gate through GPModel: measured rows are judged in energy and
! forces against a running one-nat budget, appended at fixed hyperparameters
! when the posterior explains them and answered by a warm refit when it does
! not. Verdicts, running totals and oracle calls are exact properties of this
! fixed fixture in the optimizer configuration of the build: the marginal
! likelihood fit is run by the rgmin L-BFGS or by the compatibility solver of
! a -Duse_rgmin=disabled build and lands on different hyperparameters. The
! build passes which one as the only command-line argument, `rgmin` or
! `compat`; any other value, or none, stops the test.

program rows_agree_test
  use, intrinsic :: iso_c_binding
  use gpr_optim
  implicit none

  integer, parameter :: n_coords = 6
  integer, parameter :: n_train = 5
  integer, parameter :: n_incoming = 3
  integer, parameter :: n_total = n_train + n_incoming
  real(c_double), parameter :: distances(n_total) = &
      [0.95d0, 1.05d0, 1.2d0, 1.4d0, 1.7d0, 1.3d0, 1.5d0, 0.8d0]
  integer, parameter :: expected_verdict(n_incoming) = &
      [GPR_ROWS_CONSISTENT, GPR_ROWS_CONSISTENT, GPR_ROWS_CONTRADICTED]
  real(c_double), parameter :: rgmin_evidence(n_incoming) = &
      [0.12789377938937518d0, 0.12789377938937518d0, 61.789256859723736d0]
  real(c_double), parameter :: compat_evidence(n_incoming) = &
      [0.12355774151481569d0, 0.12355774151481569d0, 61.431833043998495d0]
  real(c_double), parameter :: rgmin_fit = 0.35135591328207877d0
  real(c_double), parameter :: compat_fit = 0.35205096458692481d0
  real(c_double), parameter :: rgmin_warm = 0.088198301822012604d0
  real(c_double), parameter :: compat_warm = 0.060673582744928414d0

  type(AtomsConfig) :: atoms
  type(GPModel) :: model
  type(ModelConfig) :: config
  type(MarginalLikelihoodReport) :: fit_report
  real(c_double) :: R(n_total * n_coords), E(n_total), G(n_total * n_coords)
  real(c_double) :: lengthscale(1), evidence, magn_val, sigma2_val
  real(c_double) :: surprise_e, spreads
  real(c_double) :: mean_energy, variance_energy, mean_gradient(n_coords)
  real(c_double) :: variance_gradient(n_coords)
  real(c_double) :: expected_evidence(n_incoming)
  real(c_double) :: expected_fit, expected_warm
  character(len=16) :: solver
  integer :: ierr, verdict, i, n_rows, appends, warm_refits, oracle_calls
  integer :: solver_length, step

  if (command_argument_count() /= 1) &
    error stop 'expected one argument: rgmin or compat'
  call get_command_argument(1, solver, solver_length)
  select case (solver(1:solver_length))
  case ('rgmin')
    expected_evidence = rgmin_evidence
    expected_fit = rgmin_fit
    expected_warm = rgmin_warm
  case ('compat')
    expected_evidence = compat_evidence
    expected_fit = compat_fit
    expected_warm = compat_warm
  case default
    error stop 'unknown solver configuration: expected rgmin or compat'
  end select

  oracle_calls = 0
  do i = 1, n_train
    call evaluate(i)
  end do

  atoms = AtomsConfig(2)
  config%max_iter = 100
  config%report_level = 0
  model = GPModel(GPR_MODEL_GP)
  call model%init(config, atoms, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'init failed'
  call model%train_marginal_likelihood(R(1:n_train * n_coords), E(1:n_train), &
      G(1:n_train * n_coords), n_train, n_coords, fit_report, lengthscale, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'evidence fit failed'
  if (abs(lengthscale(1) - expected_fit) > 1.0d-9) &
    error stop 'unexpected fitted length scale'

  n_rows = n_train
  appends = 0
  warm_refits = 0
  do i = 1, n_incoming
    n_rows = n_rows + 1
    call evaluate(n_rows)
    call model%rows_agree( &
        R((n_rows - 1) * n_coords + 1:n_rows * n_coords), E(n_rows:n_rows), &
        G((n_rows - 1) * n_coords + 1:n_rows * n_coords), 1, n_coords, &
        GPR_NORM_L2, verdict, evidence, ierr)
    if (ierr /= GPR_SUCCESS) error stop 'rows_agree failed'
    if (verdict /= expected_verdict(i)) error stop 'unexpected verdict'
    if ((verdict == GPR_ROWS_CONTRADICTED) .neqv. (evidence >= 1.0d0)) &
      error stop 'verdict does not follow the one-nat budget'
    if (abs(evidence - expected_evidence(i)) > 1.0d-8) &
      error stop 'unexpected running evidence'
    if (model%n_observations() /= n_rows - 1) error stop 'judging kept rows'
    if (verdict == GPR_ROWS_CONSISTENT) then
      call model%append_fixed( &
          R((n_rows - 1) * n_coords + 1:n_rows * n_coords), E(n_rows:n_rows), &
          G((n_rows - 1) * n_coords + 1:n_rows * n_coords), 1, n_coords, ierr)
      if (ierr /= GPR_SUCCESS) error stop 'fixed append failed'
      appends = appends + 1
    else
      call model%train_warm(R(1:n_rows * n_coords), E(1:n_rows), &
          G(1:n_rows * n_coords), n_rows, n_coords, ierr)
      if (ierr /= GPR_SUCCESS) error stop 'warm refit failed'
      warm_refits = warm_refits + 1
    end if
    if (model%n_observations() /= n_rows) error stop 'row count after gate'
  end do
  if (appends /= 2 .or. warm_refits /= 1) error stop 'unexpected gate counts'
  if (oracle_calls /= n_total) error stop 'unexpected oracle count'
  call model%get_lengthscales(lengthscale, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'get_lengthscales failed'
  if (abs(lengthscale(1) - expected_warm) > 1.0d-9) &
    error stop 'warm refit hyperparameters changed'

  ! Forces alone are not judged: the energy of a row is refused when absent
  ! and judged when it is wrong although the forces are exact.
  verdict = 777
  evidence = -7.0d0
  call model%rows_agree(R(1:n_coords), E(1:0), G(1:n_coords), 1, n_coords, &
      GPR_NORM_L2, verdict, evidence, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'missing energy accepted'
  if (verdict /= 777 .or. evidence /= -7.0d0) &
    error stop 'refused judgement wrote its outputs'

  model = GPModel(GPR_MODEL_GP)
  call model%init(config, atoms, ierr)
  call model%train_marginal_likelihood(R(1:n_train * n_coords), E(1:n_train), &
      G(1:n_train * n_coords), n_train, n_coords, fit_report, lengthscale, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'second evidence fit failed'
  ! Exact forces with an energy a hundred posterior spreads off: the
  ! evidence is (100**2 - 1) / 2 nats whichever optimizer fitted the model.
  call model%predict_full(R(n_train * n_coords + 1:(n_train + 1) * n_coords), &
      mean_energy, mean_gradient, variance_energy, variance_gradient, &
      n_coords, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'predict_full failed'
  if (.not. variance_energy > 0.0d0) error stop 'no posterior spread'
  call model%rows_agree(R(n_train * n_coords + 1:(n_train + 1) * n_coords), &
      [mean_energy + 100.0d0 * sqrt(variance_energy)], mean_gradient, 1, &
      n_coords, GPR_NORM_L2, verdict, evidence, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'shifted rows_agree failed'
  if (verdict /= GPR_ROWS_CONTRADICTED) error stop 'energy surprise accepted'
  ! Captures through every binding produced 4999.5 to the shown precision;
  ! keep only a relative allowance for floating-point evaluation noise.
  if (abs(evidence - 4999.5d0) > 1.0d-12 * 4999.5d0) &
    error stop 'unexpected energy evidence'

  ! Changing the posterior through a setter must reset accumulated evidence
  ! so rows_agree never mixes evidence from two posterior states.
  spreads = sqrt(2.5d0)
  do step = 1, 4
    call model%init(config, atoms, ierr)
    if (ierr /= GPR_SUCCESS) error stop 'setter reset init failed'
    call model%train_marginal_likelihood(R(1:n_train * n_coords), E(1:n_train), &
        G(1:n_train * n_coords), n_train, n_coords, fit_report, lengthscale, &
        ierr)
    if (ierr /= GPR_SUCCESS) error stop 'setter reset train failed'

    call model%predict_full(R(n_train * n_coords + 1:(n_train + 1) * n_coords), &
        mean_energy, mean_gradient, variance_energy, variance_gradient, &
        n_coords, ierr)
    if (ierr /= GPR_SUCCESS) error stop 'setter reset predict_full failed'
    surprise_e = mean_energy + spreads * sqrt(variance_energy)
    call model%rows_agree(R(n_train * n_coords + 1:(n_train + 1) * n_coords), &
        [surprise_e], mean_gradient, 1, n_coords, GPR_NORM_L2, verdict, &
        evidence, ierr)
    if (ierr /= GPR_SUCCESS) error stop 'setter reset first rows_agree failed'
    if (verdict /= GPR_ROWS_CONSISTENT .or. abs(evidence - 0.75d0) > 1.0d-8) &
      error stop 'setter reset expected 0.75 nat before setter'

    select case (step)
    case (1)
      call model%get_sigma2(sigma2_val, ierr)
      if (ierr /= GPR_SUCCESS) error stop 'get_sigma2 failed'
      call model%set_sigma2(sigma2_val * 2.5d0, ierr)
      if (ierr /= GPR_SUCCESS) error stop 'set_sigma2 failed'
    case (2)
      call model%get_magn_sigma2(magn_val, ierr)
      if (ierr /= GPR_SUCCESS) error stop 'get_magn_sigma2 failed'
      call model%set_magn_sigma2(magn_val * 1.5d0, ierr)
      if (ierr /= GPR_SUCCESS) error stop 'set_magn_sigma2 failed'
    case (3)
      call model%get_lengthscales(lengthscale, ierr)
      if (ierr /= GPR_SUCCESS) error stop 'get_lengthscales failed'
      lengthscale(1) = lengthscale(1) * 1.1d0
      call model%set_lengthscales(lengthscale, 1, ierr)
      if (ierr /= GPR_SUCCESS) error stop 'set_lengthscales failed'
    case (4)
      call model%set_rff_features(24, 0.0d0, ierr)
      if (ierr /= GPR_SUCCESS) error stop 'set_rff_features failed'
    end select

    call model%predict_full(R((n_train + 1) * n_coords + 1:(n_train + 2) * n_coords), &
        mean_energy, mean_gradient, variance_energy, variance_gradient, &
        n_coords, ierr)
    if (ierr /= GPR_SUCCESS) error stop 'setter reset post predict_full failed'
    surprise_e = mean_energy + spreads * sqrt(variance_energy)
    call model%rows_agree( &
        R((n_train + 1) * n_coords + 1:(n_train + 2) * n_coords), &
        [surprise_e], mean_gradient, 1, n_coords, GPR_NORM_L2, verdict, &
        evidence, ierr)
    if (ierr /= GPR_SUCCESS) error stop 'setter reset second rows_agree failed'
    if (verdict /= GPR_ROWS_CONSISTENT) &
      error stop 'rows_agree mixed evidence across posterior setter'
    if (abs(evidence - 0.75d0) > 1.0d-8) &
      error stop 'rows_agree did not reset evidence after posterior setter'
  end do

  ! A released model has no handle: both calls are refused with the typed
  ! error, and the refused judgement leaves its outputs unwritten.
  call model%release()
  verdict = 777
  evidence = -7.0d0
  call model%rows_agree(R(1:n_coords), E(1:1), G(1:n_coords), 1, n_coords, &
      GPR_NORM_L2, verdict, evidence, ierr)
  if (ierr /= GPR_ERR_NULL_HANDLE) error stop 'released model was judged'
  if (verdict /= 777) error stop 'refused judgement wrote the verdict'
  if (evidence /= -7.0d0) error stop 'refused judgement wrote the evidence'
  call model%train_warm(R(1:n_train * n_coords), E(1:n_train), &
      G(1:n_train * n_coords), n_train, n_coords, ierr)
  if (ierr /= GPR_ERR_NULL_HANDLE) error stop 'released model was refitted'

contains

  subroutine evaluate(row)
    integer, intent(in) :: row
    integer :: lo, hi

    lo = (row - 1) * n_coords + 1
    hi = row * n_coords
    R(lo:hi) = [0.0d0, 0.0d0, 0.0d0, distances(row), 0.0d0, 0.0d0]
    call gpr_lj_energy(R(lo:hi), 2, 1.0d0, 1.0d0, E(row), G(lo:hi), ierr)
    if (ierr /= GPR_SUCCESS) error stop 'lj failed'
    oracle_calls = oracle_calls + 1
  end subroutine

end program
