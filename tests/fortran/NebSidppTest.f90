! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers
!
! Fortran binding tests for gpr_neb_request_sidpp:
!   - the library default reproduces explicit SIDPP bit-for-bit;
!   - a false request selects classic per-image IDPP, producing the pinned
!     initial path distinct from SIDPP and linear
!     (use_idpp = 0);
!   - both gpr_neb_search and gpr_neb_search_gp consume the request.

module neb_sidpp_callbacks
  use, intrinsic :: iso_c_binding
  use gpr_optim
  implicit none
  integer, save :: oracle_calls = 0
contains
  subroutine lj_oracle(n_coords, positions, energy, gradient, user_data) bind(C)
    integer(c_int), value :: n_coords
    real(c_double), intent(in) :: positions(n_coords)
    real(c_double), intent(out) :: energy, gradient(n_coords)
    type(c_ptr), value :: user_data
    integer :: ierr
    if (c_associated(user_data)) continue
    oracle_calls = oracle_calls + 1
    call gpr_lj_energy(positions, n_coords / 3, 1.0d0, 1.0d0, energy, gradient, ierr)
  end subroutine
end module neb_sidpp_callbacks

program neb_sidpp_test
  use, intrinsic :: iso_c_binding
  use, intrinsic :: iso_fortran_env, only: int64
  use gpr_optim
  use neb_sidpp_callbacks
  implicit none

  integer, parameter :: n_atoms = 3
  integer, parameter :: n_coords = 3 * n_atoms
  integer, parameter :: n_interior = 5
  integer, parameter :: n_total = n_interior + 2

  real(c_double), parameter :: reactant(n_coords) = [ &
      -0.5612310241546865d0, 0.0d0, 0.0d0, &
       0.5612310241546865d0, 0.0d0, 0.0d0, &
      -0.75d0, 0.95d0, 0.15d0]
  real(c_double), parameter :: product(n_coords) = [ &
      -0.5612310241546865d0, 0.0d0, 0.0d0, &
       0.5612310241546865d0, 0.0d0, 0.0d0, &
       0.75d0, -0.95d0, 0.35d0]

  real(c_double), parameter :: idpp_atom2(3, n_interior) = reshape([ &
      -0.549425849352d0,  0.871796539834d0, 0.252362156268d0, &
      -0.276747231380d0,  0.735240789065d0, 0.503059487255d0, &
      -0.005276116288d0,  0.000000000000d0, 0.874271888949d0, &
       0.271201572763d0, -0.682443989795d0, 0.610607780343d0, &
       0.543413045257d0, -0.847656360236d0, 0.423828180118d0], [3, n_interior])
  real(c_double), parameter :: idpp_energies(n_interior) = [ &
      -2.307739917090d0, -2.326913156400d0, -2.246670310989d0, &
      -2.267492929418d0, -2.308091365361d0]

  real(c_double), parameter :: sidpp_atom2(3, n_interior) = reshape([ &
      -0.464952547752d0,  0.797255807189d0, 0.439981072727d0, &
      -0.187315733319d0,  0.509432492205d0, 0.710275479271d0, &
       0.091166939153d0,  0.121016409512d0, 0.865368899772d0, &
       0.352959293011d0, -0.305998493898d0, 0.855910845991d0, &
       0.578115648024d0, -0.691217067436d0, 0.671661445087d0], [3, n_interior])
  real(c_double), parameter :: sidpp_energies(n_interior) = [ &
      -2.252352126975d0, -2.292865219533d0, -2.219091476015d0, &
      -2.240829625281d0, -2.270918467960d0]

  real(c_double), parameter :: linear_mid_energy = 2615.453971743676d0
  real(c_double), parameter :: sidpp_vs_idpp_linf = 0.376445495897d0
  real(c_double), parameter :: sidpp_vs_idpp_l2 = 0.890717601899d0
  real(c_double), parameter :: sidpp_vs_linear_linf = 0.615368899772d0
  real(c_double), parameter :: sidpp_vs_linear_l2 = 1.407978599556d0
  real(c_double), parameter :: idpp_vs_linear_linf = 0.624271888949d0
  real(c_double), parameter :: idpp_vs_linear_l2 = 1.240962135742d0

  type(NEBConfig) :: cfg
  type(AtomsConfig) :: atoms
  type(NEBResult) :: res
  real(c_double) :: lin_pos(n_coords, n_total), idpp_pos(n_coords, n_total)
  real(c_double) :: sidpp_pos(n_coords, n_total), def_pos(n_coords, n_total)
  real(c_double) :: gp_idpp_pos(n_coords, n_total), gp_sidpp_pos(n_coords, n_total)
  real(c_double), allocatable :: lin_e(:), idpp_e(:), sidpp_e(:), def_e(:)
  real(c_double) :: linf, l2
  integer :: stat, i, k
  character(len=256) :: errmsg

  cfg = NEBConfig()
  if (cfg%use_idpp /= 0) error stop 'default use_idpp must be 0'

  ! 1. Linear interpolation (use_idpp = 0).
  oracle_calls = 0
  cfg = NEBConfig()
  cfg%mode = GPR_NEB_STANDARD
  cfg%max_outer_iter = 0
  cfg%n_atoms = n_atoms
  cfg%use_idpp = 0
  cfg%verbose = 0
  call gpr_neb_search(lj_oracle, reactant, product, n_interior, cfg, res, &
      stat, errmsg)
  if (stat /= GPR_SUCCESS) error stop 'linear search failed: ' // trim(errmsg)
  if (oracle_calls /= n_total) error stop 'linear oracle calls mismatch'
  if (res%oracle_calls() /= n_total) error stop 'linear result oracle_calls'
  if (res%outer_iterations() /= 0) error stop 'linear outer_iterations'
  call collect_band(res, lin_pos, lin_e)
  call check_close(lin_pos(7, 4), 0.0d0, 1.0d-12, 'linear mid x')
  call check_close(lin_pos(8, 4), 0.0d0, 1.0d-12, 'linear mid y')
  call check_close(lin_pos(9, 4), 0.25d0, 1.0d-12, 'linear mid z')
  call check_close(lin_e(4), linear_mid_energy, 1.0d-6, 'linear mid energy')

  ! 2. Classic per-image IDPP (use_idpp = 1, SIDPP request false).
  oracle_calls = 0
  cfg = NEBConfig()
  cfg%mode = GPR_NEB_STANDARD
  cfg%max_outer_iter = 0
  cfg%n_atoms = n_atoms
  cfg%use_idpp = 1
  cfg%verbose = 0
  call gpr_neb_request_sidpp(.false., stat, errmsg)
  if (stat /= GPR_SUCCESS) error stop 'false SIDPP request failed'
  call gpr_neb_search(lj_oracle, reactant, product, n_interior, cfg, res, &
      stat, errmsg)
  if (stat /= GPR_SUCCESS) error stop 'idpp search failed: ' // trim(errmsg)
  if (oracle_calls /= n_total) error stop 'idpp oracle calls mismatch'
  if (res%oracle_calls() /= n_total) error stop 'idpp result oracle_calls'
  if (res%outer_iterations() /= 0) error stop 'idpp outer_iterations'
  call collect_band(res, idpp_pos, idpp_e)
  do i = 1, n_interior
    do k = 1, 3
      call check_close(idpp_pos(6 + k, i + 1), idpp_atom2(k, i), 1.0d-9, &
          'idpp atom2 coord')
    end do
    call check_close(idpp_e(i + 1), idpp_energies(i), 1.0d-9, 'idpp energy')
  end do

  ! 3. Sequential IDPP (use_idpp = 1, SIDPP request true).
  oracle_calls = 0
  cfg = NEBConfig()
  cfg%mode = GPR_NEB_STANDARD
  cfg%max_outer_iter = 0
  cfg%n_atoms = n_atoms
  cfg%use_idpp = 1
  cfg%verbose = 0
  call gpr_neb_request_sidpp(.true., stat, errmsg)
  if (stat /= GPR_SUCCESS) error stop 'true SIDPP request failed'
  call gpr_neb_search(lj_oracle, reactant, product, n_interior, cfg, res, &
      stat, errmsg)
  if (stat /= GPR_SUCCESS) error stop 'sidpp search failed: ' // trim(errmsg)
  if (oracle_calls /= n_total) error stop 'sidpp oracle calls mismatch'
  if (res%oracle_calls() /= n_total) error stop 'sidpp result oracle_calls'
  if (res%outer_iterations() /= 0) error stop 'sidpp outer_iterations'
  call collect_band(res, sidpp_pos, sidpp_e)
  do i = 1, n_interior
    do k = 1, 3
      call check_close(sidpp_pos(6 + k, i + 1), sidpp_atom2(k, i), 1.0d-9, &
          'sidpp atom2 coord')
    end do
    call check_close(sidpp_e(i + 1), sidpp_energies(i), 1.0d-9, 'sidpp energy')
  end do

  ! 4. The library default reproduces explicit SIDPP bit-for-bit.
  oracle_calls = 0
  cfg = NEBConfig()
  cfg%mode = GPR_NEB_STANDARD
  cfg%max_outer_iter = 0
  cfg%n_atoms = n_atoms
  cfg%use_idpp = 1
  cfg%verbose = 0
  call gpr_neb_search(lj_oracle, reactant, product, n_interior, cfg, res, &
      stat, errmsg)
  if (stat /= GPR_SUCCESS) error stop 'default search failed: ' // trim(errmsg)
  if (oracle_calls /= n_total) error stop 'default oracle calls mismatch'
  call collect_band(res, def_pos, def_e)
  call check_bit_equal_2d(def_pos, sidpp_pos, &
      'default positions differ from sidpp')
  call check_bit_equal_1d(def_e, sidpp_e, 'default energies differ from sidpp')

  ! Exact pinned pairwise differences between linear, IDPP and SIDPP.
  call band_diff(sidpp_pos, idpp_pos, linf, l2)
  call check_close(linf, sidpp_vs_idpp_linf, 1.0d-9, 'sidpp vs idpp linf')
  call check_close(l2, sidpp_vs_idpp_l2, 1.0d-9, 'sidpp vs idpp l2')

  call band_diff(sidpp_pos, lin_pos, linf, l2)
  call check_close(linf, sidpp_vs_linear_linf, 1.0d-9, 'sidpp vs linear linf')
  call check_close(l2, sidpp_vs_linear_l2, 1.0d-9, 'sidpp vs linear l2')

  call band_diff(idpp_pos, lin_pos, linf, l2)
  call check_close(linf, idpp_vs_linear_linf, 1.0d-9, 'idpp vs linear linf')
  call check_close(l2, idpp_vs_linear_l2, 1.0d-9, 'idpp vs linear l2')

  ! 5. GP-accelerated NEB entry point (gpr_neb_search_gp, max_outer_iter = 0).
  atoms = AtomsConfig(n_atoms)
  if (.not. atoms%is_valid()) error stop 'invalid atoms handle'

  oracle_calls = 0
  cfg = NEBConfig()
  cfg%mode = GPR_NEB_GP_OIE
  cfg%max_outer_iter = 0
  cfg%use_idpp = 1
  cfg%verbose = 0
  call gpr_neb_request_sidpp(.false., stat, errmsg)
  if (stat /= GPR_SUCCESS) error stop 'GP false SIDPP request failed'
  call gpr_neb_search_gp(lj_oracle, atoms, reactant, product, n_interior, cfg, &
      res, stat, errmsg)
  if (stat /= GPR_SUCCESS) error stop 'gp idpp search failed: ' // trim(errmsg)
  if (oracle_calls /= 2) error stop 'gp idpp oracle calls mismatch'
  if (res%oracle_calls() /= 2) error stop 'gp idpp result oracle_calls'
  if (res%outer_iterations() /= 0) error stop 'gp idpp outer_iterations'
  call collect_band(res, gp_idpp_pos, def_e)
  call check_bit_equal_2d(gp_idpp_pos, idpp_pos, 'gp idpp positions differ')

  oracle_calls = 0
  cfg = NEBConfig()
  cfg%mode = GPR_NEB_GP_OIE
  cfg%max_outer_iter = 0
  cfg%use_idpp = 1
  cfg%verbose = 0
  call gpr_neb_request_sidpp(.true., stat, errmsg)
  if (stat /= GPR_SUCCESS) error stop 'GP true SIDPP request failed'
  call gpr_neb_search_gp(lj_oracle, atoms, reactant, product, n_interior, cfg, &
      res, stat, errmsg)
  if (stat /= GPR_SUCCESS) error stop 'gp sidpp search failed: ' // trim(errmsg)
  if (oracle_calls /= 2) error stop 'gp sidpp oracle calls mismatch'
  if (res%oracle_calls() /= 2) error stop 'gp sidpp result oracle_calls'
  if (res%outer_iterations() /= 0) error stop 'gp sidpp outer_iterations'
  call collect_band(res, gp_sidpp_pos, def_e)
  call check_bit_equal_2d(gp_sidpp_pos, sidpp_pos, 'gp sidpp positions differ')
  call band_diff(gp_sidpp_pos, gp_idpp_pos, linf, l2)
  call check_close(linf, sidpp_vs_idpp_linf, 1.0d-9, 'gp sidpp vs idpp linf')
  call check_close(l2, sidpp_vs_idpp_l2, 1.0d-9, 'gp sidpp vs idpp l2')

  ! gfortran does not free a main-program allocatable at exit.
  deallocate(lin_e, idpp_e, sidpp_e, def_e)

  print '(a)', 'NebSidppTest: all checks passed'

contains

  subroutine check_close(got, expected, tol, label)
    real(c_double), intent(in) :: got, expected, tol
    character(len=*), intent(in) :: label
    if (abs(got - expected) > tol) then
      print '(a, a, 2(a, es20.12))', 'mismatch in ', label, &
          ': got=', got, ' expected=', expected
      error stop 'value mismatch'
    end if
  end subroutine

  subroutine check_bit_equal_1d(a, b, label)
    real(c_double), intent(in) :: a(:), b(:)
    character(len=*), intent(in) :: label
    integer :: idx
    if (size(a) /= size(b)) error stop label
    do idx = 1, size(a)
      if (transfer(a(idx), 0_int64) /= transfer(b(idx), 0_int64)) then
        error stop label
      end if
    end do
  end subroutine

  subroutine check_bit_equal_2d(a, b, label)
    real(c_double), intent(in) :: a(:, :), b(:, :)
    character(len=*), intent(in) :: label
    integer :: idx, coord
    if (size(a, 1) /= size(b, 1) .or. size(a, 2) /= size(b, 2)) error stop label
    do idx = 1, size(a, 2)
      do coord = 1, size(a, 1)
        if (transfer(a(coord, idx), 0_int64) /= &
            transfer(b(coord, idx), 0_int64)) then
          error stop label
        end if
      end do
    end do
  end subroutine

  subroutine collect_band(result_obj, positions, energies)
    type(NEBResult), intent(in) :: result_obj
    real(c_double), intent(out) :: positions(n_coords, n_total)
    real(c_double), allocatable, intent(out) :: energies(:)
    integer :: idx, ierr
    if (result_obj%n_images() /= n_total) error stop 'unexpected n_images'
    call result_obj%energies(energies, stat=ierr)
    if (ierr /= GPR_SUCCESS) error stop 'energies failed'
    if (size(energies) /= n_total) error stop 'unexpected energies length'
    do idx = 0, n_total - 1
      call result_obj%image_positions(idx, positions(:, idx + 1), n_coords, ierr)
      if (ierr /= GPR_SUCCESS) error stop 'image_positions failed'
    end do
  end subroutine

  subroutine band_diff(a, b, linf_out, l2_out)
    real(c_double), intent(in) :: a(n_coords, n_total), b(n_coords, n_total)
    real(c_double), intent(out) :: linf_out, l2_out
    real(c_double) :: d
    integer :: idx, coord
    linf_out = 0.0d0
    l2_out = 0.0d0
    do idx = 2, n_interior + 1
      do coord = 1, n_coords
        d = a(coord, idx) - b(coord, idx)
        if (abs(d) > linf_out) linf_out = abs(d)
        l2_out = l2_out + d * d
      end do
    end do
    l2_out = sqrt(l2_out)
  end subroutine

end program neb_sidpp_test
