! SPDX-License-Identifier: MIT
! The periodic local band through the Fortran module, on the same heptamer
! pair as the Python test. Counts, energies and the barrier match that path.

module periodic_oracle
  use, intrinsic :: iso_c_binding
  implicit none
  interface
    subroutine periodic_morse(n_coords, positions, energy, gradient, user_data) &
        bind(C, name='periodic_morse')
      import :: c_int, c_double, c_ptr
      integer(c_int), value :: n_coords
      real(c_double), intent(in) :: positions(*)
      real(c_double), intent(out) :: energy, gradient(*)
      type(c_ptr), value :: user_data
    end subroutine
  end interface
contains
  subroutine morse_oracle(n_coords, positions, energy, gradient, user_data) &
      bind(C)
    integer(c_int), value :: n_coords
    real(c_double), intent(in) :: positions(n_coords)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out) :: gradient(n_coords)
    type(c_ptr), value :: user_data
    call periodic_morse(n_coords, positions, energy, gradient, user_data)
  end subroutine
end module periodic_oracle

module periodic_case_iface
  use, intrinsic :: iso_c_binding
  implicit none
  type, bind(C) :: periodic_system_t
    integer(c_int) :: n_atoms
    integer(c_int) :: n_fixed
    type(c_ptr) :: reactant
    type(c_ptr) :: product
    type(c_ptr) :: atomic_numbers
    type(c_ptr) :: is_fixed
    real(c_double) :: cell(9)
  end type
  interface
    integer(c_int) function periodic_system_load(dir, system) &
        bind(C, name='periodic_system_load')
      import :: c_int, c_char, periodic_system_t
      character(kind=c_char), intent(in) :: dir(*)
      type(periodic_system_t), intent(out) :: system
    end function
    subroutine periodic_system_free(system) bind(C, name='periodic_system_free')
      import :: periodic_system_t
      type(periodic_system_t), intent(inout) :: system
    end subroutine
    integer(c_int) function periodic_matches_python(energies, n_total, barrier, &
        oracle_calls, max_image, why, why_cap) &
        bind(C, name='periodic_matches_python')
      import :: c_int, c_double, c_char
      real(c_double), intent(in) :: energies(*)
      integer(c_int), value :: n_total, oracle_calls, max_image, why_cap
      real(c_double), value :: barrier
      character(kind=c_char), intent(out) :: why(*)
    end function
  end interface
end module periodic_case_iface

program periodic_band_test
  use, intrinsic :: iso_c_binding
  use gpr_optim
  use periodic_case_iface
  use periodic_oracle, only: morse_oracle
  implicit none

  ! The Python test's reading of this heptamer pair.
  integer, parameter :: n_expected = 343, n_fixed_expected = 168, n_images = 8
  real(c_double), parameter :: fmax = 0.01d0
  integer, parameter :: steps = 400
  character(len=*), parameter :: inputs = &
      'paper/jcim/records/periodic/inputs/heptamer' // c_null_char

  type(periodic_system_t), target :: system
  type(AtomsConfig) :: atoms
  type(PeriodicBandConfig) :: band
  type(LocalBandConfig) :: local
  type(NEBResult) :: path
  type(NEBReport) :: report
  real(c_double), pointer :: reactant(:), product(:)
  integer(c_int), pointer :: numbers(:), frozen(:)
  real(c_double), allocatable :: energies(:), image(:)
  integer, allocatable :: z(:), is_frozen(:)
  character(kind=c_char) :: why(256)
  character(len=256) :: message
  integer :: stat, i, atom, failures

  failures = 0
  call gpr_check_abi(stat, message)
  if (stat /= GPR_SUCCESS) then
    print *, trim(message)
    error stop 1
  end if

  band = gpr_periodic_band_config_defaults()
  if (band%fmax /= 0.05d0 .or. band%steps /= 1000 .or. &
      band%max_move /= 0.2d0 .or. band%initial /= GPR_PERIODIC_BAND_LINEAR .or. &
      band%convergence_norm /= GPR_PERIODIC_NORM_UNSET) then
    print *, 'periodic defaults drifted'
    failures = failures + 1
  end if

  if (periodic_system_load(inputs, system) /= 0) error stop 'con read failed'
  if (system%n_atoms /= n_expected .or. system%n_fixed /= n_fixed_expected) then
    print *, 'atom counts', system%n_atoms, system%n_fixed
    failures = failures + 1
  end if
  call c_f_pointer(system%reactant, reactant, [3 * system%n_atoms])
  call c_f_pointer(system%product, product, [3 * system%n_atoms])
  call c_f_pointer(system%atomic_numbers, numbers, [system%n_atoms])
  call c_f_pointer(system%is_fixed, frozen, [system%n_atoms])
  allocate(z(system%n_atoms), is_frozen(system%n_atoms))
  z = int(numbers)
  is_frozen = int(frozen)

  atoms = AtomsConfig(int(system%n_atoms), is_frozen=is_frozen /= 0, &
      atomic_nrs=z, stat=stat, errmsg=message)
  if (stat /= GPR_SUCCESS) then
    print *, trim(message)
    error stop 1
  end if
  if (atoms%n_moving() /= n_expected - n_fixed_expected) &
      failures = failures + 1

  local = gpr_local_band_config_defaults()
  band%fmax = fmax
  band%steps = steps
  band%convergence_norm = GPR_NORM_L2
  band%verbose = 0
  call gpr_neb_search_periodic(morse_oracle, reactant, product, n_images, &
      path, stat, message, periodic=band, local=local, atoms=atoms, &
      box=system%cell, user_data=c_loc(system%cell))
  if (stat /= GPR_SUCCESS .or. .not. path%is_valid()) then
    print *, 'search failed: ', trim(message)
    error stop 1
  end if
  if (.not. path%converged() .or. path%n_images() /= n_images + 2) then
    print *, 'not the python band', path%converged(), path%n_images()
    failures = failures + 1
  end if
  call path%report(report, stat, message)
  if (stat /= GPR_SUCCESS .or. report%certified /= 0 .or. &
      report%n_certificate_calls /= 0) then
    print *, 'certificate was not separate from the search'
    failures = failures + 1
  end if

  allocate(image(3 * system%n_atoms))
  call path%energies(energies, stat, message)
  do i = 0, path%n_images() - 1
    call path%image_positions(i, image, 3 * system%n_atoms, stat)
    do atom = 1, system%n_atoms
      if (is_frozen(atom) == 0) cycle
      if (any(image(3 * atom - 2:3 * atom) /= reactant(3 * atom - 2:3 * atom))) &
          failures = failures + 1
    end do
  end do

  why = c_null_char
  if (periodic_matches_python(energies, int(path%n_images(), c_int), &
      path%barrier(), int(path%oracle_calls(), c_int), &
      int(path%max_energy_image(), c_int), why, int(size(why), c_int)) /= 0) then
    print *, 'python path: ', why
    print *, 'calls', path%oracle_calls(), 'barrier', path%barrier(), &
        'image', path%max_energy_image()
    do i = 1, size(energies)
      print *, 'E', i - 1, energies(i)
    end do
    failures = failures + 1
  end if

  if (allocated(image)) deallocate(image)
  if (allocated(energies)) deallocate(energies)
  if (allocated(z)) deallocate(z)
  if (allocated(is_frozen)) deallocate(is_frozen)
  call path%release()
  call periodic_system_free(system)
  if (failures /= 0) error stop failures
end program periodic_band_test
