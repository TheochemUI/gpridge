! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers
!
! Searches through the Fortran module: a Muller-Brown NEB and a dimer on a
! two-atom bond with Fortran callbacks, runtime configuration errors as
! stat/errmsg, and an oracle that never recovers as GPR_ERR_ORACLE.

module search_test_callbacks
  use, intrinsic :: iso_c_binding
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
  use gpridge
  implicit none

  real(c_double), parameter :: barrier_length = 3.0d0
  integer :: oracle_calls = 0
  integer :: fail_from = -1
  integer :: retain_calls = 0

contains

  ! gpr_retain_rows_fn: keep the newest three rows (0-based indices).
  integer(c_int) function keep_newest(n_rows, n_coords, positions, keep, &
      n_keep, user_data) bind(C)
    integer(c_int), value :: n_rows, n_coords
    real(c_double), intent(in) :: positions(n_coords, n_rows)
    integer(c_int), intent(out) :: keep(n_rows)
    integer(c_int), intent(out) :: n_keep
    type(c_ptr), value :: user_data
    integer(c_int) :: first, i

    retain_calls = retain_calls + 1
    first = max(0_c_int, n_rows - 3_c_int)
    n_keep = n_rows - first
    do i = 1, n_keep
      keep(i) = first + i - 1
    end do
    keep_newest = 0
  end function

  subroutine mb_oracle(n_coords, positions, energy, gradient, user_data) &
      bind(C)
    integer(c_int), value :: n_coords
    real(c_double), intent(in) :: positions(n_coords)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out) :: gradient(n_coords)
    type(c_ptr), value :: user_data

    call gpr_muller_brown_energy(positions(1:2), energy, gradient(1:2))
    if (fail_from >= 0 .and. oracle_calls >= fail_from) &
        energy = ieee_value(energy, ieee_quiet_nan)
    oracle_calls = oracle_calls + 1
  end subroutine

  ! E(r) = d**4 / 4 - d**2 / 2, d = r - barrier_length: a maximum at d = 0.
  subroutine bond_force(n_atoms, positions, atomic_nrs, forces, energy, &
      variance, box, user_data) bind(C)
    integer(c_long), value :: n_atoms
    real(c_double), intent(in) :: positions(3 * n_atoms)
    integer(c_int), intent(in) :: atomic_nrs(n_atoms)
    real(c_double), intent(out) :: forces(3 * n_atoms)
    real(c_double), intent(out) :: energy
    type(c_ptr), value :: variance, box, user_data
    real(c_double) :: delta(3), r, d, scale

    delta = positions(4:6) - positions(1:3)
    r = norm2(delta)
    d = r - barrier_length
    energy = 0.25d0 * d**4 - 0.5d0 * d**2
    scale = -(d**3 - d) / r
    forces(1:3) = -scale * delta
    forces(4:6) = scale * delta
    if (n_atoms > 2) forces(7:) = 0.0d0
    oracle_calls = oracle_calls + 1
  end subroutine

end module search_test_callbacks

program search_test
  use, intrinsic :: iso_c_binding
  use gpridge
  use search_test_callbacks
  implicit none

  real(c_double), parameter :: r_reactant(2) = [-0.558224d0, 1.441726d0]
  real(c_double), parameter :: r_product(2) = [0.623499d0, 0.028038d0]
  type(NEBConfig) :: neb_config
  type(NEBResult) :: path
  type(DimerConfig) :: dimer_config, library_defaults
  type(DimerReport) :: report
  type(MinimizeConfig) :: min_config
  type(TrainingConfig) :: training
  type(AtomsConfig) :: atoms
  real(c_double), allocatable :: energies(:)
  real(c_double) :: R(6), orient(6), saddle(6), e_saddle
  real(c_double) :: r_min_init(2), r_min_final(2), e_min_final
  real(c_double) :: r_capped(2), e_capped, r_default(2), e_default
  real(c_double) :: g_start(2), e_start
  logical :: min_converged
  integer :: min_calls, capped_calls, default_calls
  character(len=256) :: message
  integer :: stat

  ! Version and ABI
  call gpr_check_abi(stat)
  if (stat /= GPR_SUCCESS) error stop 'ABI check failed'
  if (len(gpr_version_string()) == 0) error stop 'empty version string'

  ! Runtime configuration errors come back as stat and errmsg.
  message = ''
  call gpr_set_linalg_mode('fastest', stat, message)
  if (stat /= GPR_ERR_INVALID_ARG) error stop 'bad linalg mode accepted'
  if (index(message, 'fastest') == 0) error stop 'linalg mode message'
  call gpr_set_linalg_mode('library', stat)
  if (stat /= GPR_SUCCESS) error stop 'library mode refused'
  if (gpr_linalg_mode() /= 'library') error stop 'linalg mode not reported'
  call gpr_set_linalg_mode('reproducible')
  call gpr_set_training_product('scheme2:quad', stat, message)
  if (stat /= GPR_ERR_INVALID_ARG) error stop 'bad scheme accepted'
  if (gpr_training_product_configured()) error stop 'bad scheme kept'
  call gpr_set_training_product('scheme2:fp64', stat)
  if (stat /= GPR_SUCCESS) error stop 'scheme2:fp64 refused'
  if (.not. gpr_training_product_configured()) error stop 'scheme not kept'
  call gpr_set_training_product('')

  ! The Fortran defaults are the library's, field by field through the
  ! last member (a layout mismatch shifts the tail).
  library_defaults = gpr_dimer_config_defaults()
  if (library_defaults%dimer_sep /= dimer_config%dimer_sep) &
      error stop 'dimer_sep default'
  if (library_defaults%gp_max_iter /= dimer_config%gp_max_iter) &
      error stop 'gp_max_iter default'
  if (library_defaults%use_psis_deterministic /= &
      dimer_config%use_psis_deterministic) error stop 'psis default'
  if (library_defaults%es_delta_explore /= dimer_config%es_delta_explore) &
      error stop 'es_delta_explore default'
  if (library_defaults%es_half_life /= dimer_config%es_half_life) &
      error stop 'es_half_life default'
  if (library_defaults%use_ff_prior_mean /= dimer_config%use_ff_prior_mean) &
      error stop 'use_ff_prior_mean default'

  ! Muller-Brown NEB from minimum A to minimum B.
  neb_config%mode = GPR_NEB_STANDARD
  neb_config%verbose = 0
  neb_config%max_outer_iter = 400
  neb_config%conv_tol = 0.5d0
  call gpr_neb_search(mb_oracle, r_reactant, r_product, 7, neb_config, path, stat)
  if (stat /= GPR_SUCCESS) error stop 'Muller-Brown NEB failed'
  if (.not. path%converged()) error stop 'Muller-Brown NEB not converged'
  if (path%convergence_status() == GPR_NEB_NOT_CONVERGED) &
      error stop 'convergence status'
  call path%energies(energies, stat)
  if (stat /= GPR_SUCCESS .or. size(energies) /= 9) error stop 'energies'
  deallocate(energies)
  print '(a, f8.3, a, i0, a)', 'muller-brown barrier ', path%barrier(), &
      ' after ', oracle_calls, ' oracle calls'
  if (abs(path%barrier() - 106.0d0) > 12.0d0) error stop 'barrier'
  call path%release()

  ! An oracle that never recovers is GPR_ERR_ORACLE with a message.
  oracle_calls = 0
  fail_from = 4
  message = ''
  call gpr_neb_search(mb_oracle, r_reactant, r_product, 7, neb_config, path, &
      stat, message)
  if (stat /= GPR_ERR_ORACLE) error stop 'oracle failure status'
  if (len_trim(message) == 0) error stop 'oracle failure message'
  if (path%is_valid()) error stop 'failed search returned a path'
  fail_from = -1

  ! Dimer on the bond from 0.3 A past its maximum.
  atoms = AtomsConfig(2)
  dimer_config%T_dimer = 1.0d-3
  R = [0.0d0, 0.0d0, 0.0d0, 0.0d0, 0.0d0, barrier_length + 0.3d0]
  orient = [0.0d0, 0.0d0, -sqrt(0.5d0), 0.0d0, 0.0d0, sqrt(0.5d0)]
  oracle_calls = 0
  call gpr_dimer_search(bond_force, atoms, R, orient, dimer_config, saddle, &
      e_saddle, report, stat, message)
  if (stat /= GPR_SUCCESS) error stop 'dimer search failed'
  if (report%converged /= 1) error stop 'dimer not converged'
  if (report%stop /= GPR_DIMER_STOP_FORCE_CONVERGED) error stop 'dimer stop'
  if (abs(norm2(saddle(4:6) - saddle(1:3)) - barrier_length) > 0.02d0) &
      error stop 'dimer missed the maximum'
  if (report%certified /= 1) error stop 'dimer not certified'
  if (report%n_force_calls + report%n_certificate_calls /= oracle_calls) &
      error stop 'force call count'

  ! The same search with a user row selection that keeps the newest rows.
  retain_calls = 0
  training%retain_rows = c_funloc(keep_newest)
  call gpr_dimer_search(bond_force, atoms, R, orient, dimer_config, saddle, &
      e_saddle, report, stat, message, training=training)
  if (stat /= GPR_SUCCESS) error stop 'dimer search with training failed'
  if (report%converged /= 1) error stop 'dimer with training not converged'
  if (retain_calls == 0) error stop 'retain_rows never called'

  ! A size mismatch is refused before the library is called.
  call gpr_dimer_search(bond_force, atoms, R(1:3), orient, dimer_config, &
      saddle, e_saddle, report, stat)
  if (stat /= GPR_ERR_INVALID_ARG) error stop 'size mismatch accepted'

  ! Minimizer on Muller-Brown with gpr_minimize_request_max_inner_steps.
  min_config = MinimizeConfig()
  if (min_config%n_initial_perturb /= 4) &
      error stop 'MinimizeConfig n_initial_perturb default'
  min_config%verbose = 0
  call gpr_minimize_request_max_inner_steps(0, stat, message)
  if (stat /= GPR_ERR_INVALID_ARG) &
      error stop 'max_inner_steps=0 accepted in Fortran'
  if (index(message, 'max_inner_steps') == 0) &
      error stop 'max_inner_steps=0 message missing'

  call gpr_minimize_request_max_inner_steps(5, stat, message)
  if (stat /= GPR_SUCCESS) &
      error stop 'gpr_minimize_request_max_inner_steps(5) failed'
  min_config%max_iter = 2
  r_min_init = r_reactant
  oracle_calls = 0
  call gpr_minimize(mb_oracle, r_min_init, atoms, min_config, r_min_final, &
      e_min_final, min_converged, min_calls, stat, message)
  if (stat /= GPR_SUCCESS) error stop 'Fortran gpr_minimize failed'
  if (min_calls < 1 .or. min_calls /= oracle_calls) &
      error stop 'Fortran gpr_minimize oracle call count'

  ! One outer cycle without perturbations on Muller-Brown from (-0.5, 1.4).
  ! A cap of one inner surrogate step ends the cycle at the start point with
  ! the single initial measurement. The default cap relaxes the surrogate
  ! and measures the relaxed point as well, which has a lower energy.
  atoms = AtomsConfig(1)
  min_config%n_initial_perturb = 0
  min_config%max_iter = 1
  min_config%conv_tol = 1.0d-3
  r_min_init = [-0.5d0, 1.4d0]
  call gpr_muller_brown_energy(r_min_init, e_start, g_start)

  call gpr_minimize_request_max_inner_steps(1, stat, message)
  if (stat /= GPR_SUCCESS) &
      error stop 'gpr_minimize_request_max_inner_steps(1) failed'
  oracle_calls = 0
  call gpr_minimize(mb_oracle, r_min_init, atoms, min_config, r_capped, &
      e_capped, min_converged, capped_calls, stat, message)
  if (stat /= GPR_SUCCESS) error stop 'capped Fortran gpr_minimize failed'
  if (capped_calls /= 1 .or. oracle_calls /= 1) &
      error stop 'max_inner_steps=1 did not cap the inner steps'
  if (any(r_capped /= r_min_init) .or. e_capped /= e_start) &
      error stop 'max_inner_steps=1 moved off the start point'

  oracle_calls = 0
  call gpr_minimize(mb_oracle, r_min_init, atoms, min_config, r_default, &
      e_default, min_converged, default_calls, stat, message)
  if (stat /= GPR_SUCCESS) error stop 'default Fortran gpr_minimize failed'
  if (default_calls /= 2 .or. oracle_calls /= 2) &
      error stop 'default inner steps did not reach a second measurement'
  if (.not. e_default < e_capped - 1.0d0) &
      error stop 'default inner steps did not lower the energy'

  print '(a)', 'fortran search test passed'
end program search_test
