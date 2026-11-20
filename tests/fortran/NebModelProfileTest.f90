! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers
!
! gpr_neb_request_model_profile on the adatom band of GpNebTest.f90. The
! request reaches the GP band, where the two classic profiles make the same
! run, and a search without a request runs the library default. The next
! search consumes the request, whatever its mode. A value outside the
! enumerators is refused and leaves the earlier request in place. The pinned
! counts are those of the reproducible linalg mode, which the test selects as
! GpNebTest.f90 does: there they do not move with the BLAS or LAPACK build or
! the OpenBLAS kernel set.

module neb_model_profile_callbacks
  use, intrinsic :: iso_c_binding
  use gpr_optim
  implicit none

  integer, parameter :: nx = 5, ny = 4
  integer, parameter :: n_frozen = nx * ny, n_atoms = n_frozen + 1
  real(c_double), parameter :: spacing = 1.122462048309373d0
  real(c_double) :: layer(3 * n_frozen)
  real(c_double) :: layer_energy = 0.0d0
  integer :: oracle_calls = 0

contains

  subroutine build_layer()
    real(c_double) :: g(3 * n_frozen)
    integer :: i, j, k
    do j = 0, ny - 1
      do i = 0, nx - 1
        k = 3 * (j * nx + i)
        layer(k + 1:k + 3) = [i * spacing, j * spacing, 0.0d0]
      end do
    end do
    call gpr_lj_energy(layer, n_frozen, 1.0d0, 1.0d0, layer_energy, g)
  end subroutine

  ! Interaction energy of the adatom with the layer, every atom's gradient.
  subroutine system_energy(x, energy, gradient)
    real(c_double), intent(in) :: x(3 * n_atoms)
    real(c_double), intent(out) :: energy, gradient(3 * n_atoms)
    call gpr_lj_energy(x, n_atoms, 1.0d0, 1.0d0, energy, gradient)
    energy = energy - layer_energy
  end subroutine

  subroutine full_oracle(n_coords, positions, energy, gradient, user_data) &
      bind(C)
    integer(c_int), value :: n_coords
    real(c_double), intent(in) :: positions(n_coords)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out) :: gradient(n_coords)
    type(c_ptr), value :: user_data
    oracle_calls = oracle_calls + 1
    call system_energy(positions, energy, gradient)
  end subroutine

  ! The adatom alone in the fixed layer.
  subroutine adatom_oracle(n_coords, positions, energy, gradient, user_data) &
      bind(C)
    integer(c_int), value :: n_coords
    real(c_double), intent(in) :: positions(n_coords)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out) :: gradient(n_coords)
    type(c_ptr), value :: user_data
    real(c_double) :: x(3 * n_atoms), g(3 * n_atoms)
    oracle_calls = oracle_calls + 1
    x(1:3 * n_frozen) = layer
    x(3 * n_frozen + 1:) = positions(1:3)
    call system_energy(x, energy, g)
    gradient(1:3) = g(3 * n_frozen + 1:)
  end subroutine

  subroutine relax_adatom(adatom)
    real(c_double), intent(inout) :: adatom(3)
    real(c_double) :: x(3 * n_atoms), g(3 * n_atoms), e
    integer :: it
    x(1:3 * n_frozen) = layer
    do it = 1, 40000
      x(3 * n_frozen + 1:) = adatom
      call system_energy(x, e, g)
      ! Step, then test, as GpNebTest.f90 does: both tests start their bands
      ! from the same hollow.
      adatom = adatom - 0.004d0 * g(3 * n_frozen + 1:)
      if (sum(g(3 * n_frozen + 1:)**2) < 1.0d-20) exit
    end do
  end subroutine

end module neb_model_profile_callbacks

program neb_model_profile_test
  use, intrinsic :: iso_c_binding
  use gpr_optim
  use neb_model_profile_callbacks
  use neb_model_profile_contract
  implicit none

  integer, parameter :: n_images = 5
  type(AtomsConfig) :: atoms
  type(NEBConfig) :: plain_config, gp_config
  type(NEBResult) :: path
  type(NEBReport) :: report
  real(c_double) :: hollow_a(3), hollow_b(3)
  real(c_double) :: initial(3 * n_atoms), final_state(3 * n_atoms)
  real(c_double) :: plain_barrier, barrier, extended, chemgp, gprd_zbl
  logical :: frozen(n_atoms)
  character(len=256) :: message
  integer :: plain_calls, calls, extended_count, chemgp_count, stat

  call gpr_check_abi()
  call gpr_set_linalg_mode('reproducible', stat, message)
  if (stat /= GPR_SUCCESS) error stop 'reproducible linalg mode'
  if (gpr_linalg_mode() /= 'reproducible') error stop 'linalg mode name'
  call build_layer()
  hollow_a = [1.5d0 * spacing, 1.5d0 * spacing, 0.8d0]
  call relax_adatom(hollow_a)
  hollow_b = [4.0d0 * spacing - hollow_a(1), hollow_a(2), hollow_a(3)]
  initial(1:3 * n_frozen) = layer
  initial(3 * n_frozen + 1:) = hollow_a
  final_state(1:3 * n_frozen) = layer
  final_state(3 * n_frozen + 1:) = hollow_b

  plain_config = NEBConfig()
  plain_config%mode = GPR_NEB_STANDARD
  plain_config%verbose = 0
  plain_config%use_idpp = 0
  plain_config%max_outer_iter = 2000
  plain_config%climbing_image = 1
  plain_config%conv_tol = 0.05d0
  call plain_band(plain_calls, plain_barrier)
  print '(a, f8.4, a, i0, a)', 'plain CI-NEB barrier ', plain_barrier, &
      ' after ', plain_calls, ' oracle calls'

  frozen = .true.
  frozen(n_atoms) = .false.
  atoms = AtomsConfig(n_atoms, is_frozen=frozen)
  if (atoms%n_moving() /= 1) error stop 'adatom atoms'
  gp_config = NEBConfig()
  gp_config%mode = GPR_NEB_GP_OIE
  gp_config%verbose = 0
  gp_config%use_idpp = 0
  gp_config%climbing_image = 1
  gp_config%conv_tol = 0.05d0
  gp_config%max_outer_iter = 150

  ! No request runs the library default; a request for it makes the same
  ! run.
  call gp_band('no request', extended_count, extended)
  call check_count(extended_count, extended_calls, 'no request')
  call gpr_neb_request_model_profile(GPR_PROFILE_EXTENDED)
  call gp_band('extended', calls, barrier)
  if (calls /= extended_count .or. barrier /= extended) &
      error stop 'a request for the default changed the run'

  ! The refused value keeps the CHEMGP request. CHEMGP and GPRD_ZBL are one
  ! classic GP, so they make the same run, and it is not the default's.
  call gpr_neb_request_model_profile(GPR_PROFILE_CHEMGP)
  message = ''
  call gpr_neb_request_model_profile(99_c_int, stat, message)
  if (stat /= GPR_ERR_INVALID_ARG) error stop 'profile 99 accepted'
  if (index(message, 'model profile 99') == 0) error stop 'profile message'
  call gp_band('chemgp', chemgp_count, chemgp)
  call check_count(chemgp_count, classic_calls, 'chemgp')
  call gpr_neb_request_model_profile(GPR_PROFILE_GPRD_ZBL)
  call gp_band('gprd_zbl', calls, gprd_zbl)
  if (calls /= chemgp_count .or. gprd_zbl /= chemgp) &
      error stop 'gprd_zbl and chemgp made different runs'
  if (chemgp_count == extended_count .and. chemgp == extended) &
      error stop 'the classic request did not reach the band'

  ! A band without a GP consumes the request and runs as before; the GP
  ! band after it runs the default.
  call gpr_neb_request_model_profile(GPR_PROFILE_GPRD_ZBL)
  call plain_band(calls, barrier)
  if (calls /= plain_calls .or. barrier /= plain_barrier) &
      error stop 'a request changed the plain band'
  call gp_band('after the plain band', calls, barrier)
  if (calls /= extended_count .or. barrier /= extended) &
      error stop 'the plain band left the request in place'

  call atoms%release()
  print '(a)', 'fortran NEB model profile test passed'

contains

  subroutine plain_band(n_calls, band_barrier)
    integer, intent(out) :: n_calls
    real(c_double), intent(out) :: band_barrier
    oracle_calls = 0
    call gpr_neb_search(adatom_oracle, hollow_a, hollow_b, n_images, &
        plain_config, path, stat, message)
    if (stat /= GPR_SUCCESS) error stop 'plain adatom NEB failed'
    if (.not. path%converged()) error stop 'plain adatom NEB not converged'
    n_calls = oracle_calls
    band_barrier = path%barrier()
    call path%release()
  end subroutine

  subroutine gp_band(label, n_calls, band_barrier)
    character(len=*), intent(in) :: label
    integer, intent(out) :: n_calls
    real(c_double), intent(out) :: band_barrier
    oracle_calls = 0
    call gpr_neb_search_gp(full_oracle, atoms, initial, final_state, &
        n_images, gp_config, path, stat, message)
    if (stat /= GPR_SUCCESS) error stop 'GP NEB failed'
    call path%report(report, stat)
    if (stat /= GPR_SUCCESS) error stop 'report failed'
    print '(3a, f15.12, a, i0, a)', 'GP-OIE NEB (', label, '): barrier ', &
        report%barrier, ' after ', oracle_calls, ' oracle calls'
    if (report%converged /= 1) error stop 'GP band not converged'
    if (report%gp_used /= 1) error stop 'GP band without a GP'
    if (report%callback_calls /= oracle_calls) error stop 'GP call count'
    if (abs(report%barrier - plain_barrier) > 0.02d0) error stop 'GP barrier'
    n_calls = oracle_calls
    band_barrier = report%barrier
    call path%release()
  end subroutine

  ! The count must equal expected; expected < 0 leaves it unchecked.
  subroutine check_count(n_calls, expected, label)
    integer, intent(in) :: n_calls, expected
    character(len=*), intent(in) :: label
    if (expected < 0) return
    if (n_calls /= expected) then
      print '(2a, i0, a, i0)', label, ': oracle calls ', n_calls, &
          ', expected ', expected
      error stop 'oracle calls differ from the pin'
    end if
  end subroutine

end program neb_model_profile_test
