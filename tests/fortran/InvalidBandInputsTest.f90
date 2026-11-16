! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers

module invalid_band_callbacks
  use, intrinsic :: iso_c_binding
  implicit none
  integer :: calls = 0
contains
  subroutine force(n, positions, atomic_nrs, forces, energy, variance, &
      box, user_data) bind(C)
    integer(c_long), value :: n
    real(c_double), intent(in) :: positions(3 * n)
    integer(c_int), intent(in) :: atomic_nrs(n)
    real(c_double), intent(out) :: forces(3 * n), energy
    type(c_ptr), value :: variance, box, user_data
    calls = calls + 1
    forces = 0.0d0
    energy = 0.0d0
  end subroutine
end module

program invalid_band_inputs
  use, intrinsic :: iso_c_binding
  use gpr_optim
  use invalid_band_callbacks
  implicit none
  real(c_double) :: initial(6), final_state(6)
  integer :: short(1), empty(0), long(3)
  type(AtomsConfig) :: descriptor

  initial = [0.0d0, 0.0d0, 0.0d0, 1.0d0, 0.0d0, 0.0d0]
  final_state = initial
  final_state(4) = 2.0d0
  short = 1
  long = 1
  call reject(short, 6)
  call reject(empty, 6)
  call reject(long, 6)
  call reject(short, 5)
  descriptor = AtomsConfig(2)
  if (.not. descriptor%is_valid()) error stop 'invalid atom descriptor'
  call reject(short, 6, descriptor)
  call reject(long, 6, descriptor)

contains
  subroutine reject(numbers, n_coords, atoms)
    integer, intent(in) :: numbers(:), n_coords
    type(AtomsConfig), intent(in), optional :: atoms
    type(NEBResult) :: path
    integer :: stat
    character(len=256) :: message

    message = ''
    call gpr_neb_search_local_potential(force, numbers, initial(:n_coords), &
        final_state(:n_coords), 3, path, stat, message, atoms=atoms)
    if (stat /= GPR_ERR_INVALID_ARG) error stop 'local band accepts bad species'
    if (index(message, 'atomic_nrs') == 0) error stop 'local species diagnostic'
    if (path%is_valid()) error stop 'local band returns an invalid-input path'
    if (calls /= 0) error stop 'local band calls an invalid-input oracle'

    message = ''
    call gpr_neb_search_periodic_potential(force, numbers, initial(:n_coords), &
        final_state(:n_coords), 3, path, stat, message, atoms=atoms)
    if (stat /= GPR_ERR_INVALID_ARG) error stop 'periodic band accepts bad species'
    if (index(message, 'atomic_nrs') == 0) error stop 'periodic species diagnostic'
    if (path%is_valid()) error stop 'periodic band returns an invalid-input path'
    if (calls /= 0) error stop 'periodic band calls an invalid-input oracle'
  end subroutine
end program
