! SPDX-License-Identifier: MIT
! A periodic local band through the Fortran module: one atom slides across
! a frozen neighbour in an orthorhombic cell.
!
!   gfortran fortran/gpr_optim.f90 fortran_periodic_band.f90 \
!       $(pkg-config --libs gpr_optim) -lstdc++

module periodic_slide
  use, intrinsic :: iso_c_binding
  implicit none
contains
  subroutine oracle(n_coords, x, energy, gradient, user_data) bind(C)
    integer(c_int), value :: n_coords
    real(c_double), intent(in) :: x(n_coords)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out) :: gradient(n_coords)
    type(c_ptr), value :: user_data
    integer :: i
    energy = 0.0d0
    do i = 1, n_coords
      energy = energy + 0.5d0 * x(i) * x(i)
      gradient(i) = x(i)
    end do
  end subroutine
end module periodic_slide

program fortran_periodic_band
  use, intrinsic :: iso_c_binding
  use gpr_optim
  use periodic_slide, only: oracle
  implicit none

  integer, parameter :: n_atoms = 2, n_images = 3
  real(c_double) :: reactant(3 * n_atoms), product(3 * n_atoms)
  real(c_double) :: cell(9), image(3 * n_atoms)
  real(c_double), allocatable :: energies(:)
  integer :: numbers(n_atoms), stat, i
  logical :: frozen(n_atoms)
  type(AtomsConfig) :: atoms
  type(PeriodicBandConfig) :: band
  type(NEBResult) :: path
  type(NEBReport) :: report
  character(len=256) :: message

  call gpr_check_abi(stat, message)
  if (stat /= GPR_SUCCESS) error stop message
  print *, 'gpr_optim ', trim(gpr_version_string()), ', periodic band'

  reactant = [0.4d0, 0.0d0, 0.0d0, 0.2d0, 0.0d0, 0.0d0]
  product = [-0.3d0, 0.0d0, 0.0d0, 0.2d0, 0.0d0, 0.0d0]
  cell = 0.0d0
  cell(1) = 8.0d0
  cell(5) = 8.0d0
  cell(9) = 8.0d0
  frozen = [.false., .true.]
  numbers = 1
  atoms = AtomsConfig(n_atoms, is_frozen=frozen, atomic_nrs=numbers, &
      stat=stat, errmsg=message)
  if (stat /= GPR_SUCCESS) error stop message

  band = PeriodicBandConfig()
  band%verbose = 0
  band%fmax = 0.05d0
  band%steps = 40
  band%convergence_norm = GPR_NORM_L2
  call gpr_neb_search_periodic(oracle, reactant, product, n_images, path, &
      stat, message, periodic=band, atoms=atoms, box=cell)
  if (stat /= GPR_SUCCESS) error stop message
  call path%report(report, stat, message)
  if (stat /= GPR_SUCCESS) error stop message
  call path%energies(energies, stat, message)
  if (stat /= GPR_SUCCESS) error stop message
  do i = 0, path%n_images() - 1
    print '(a, i0, a, f9.4)', 'image ', i, '  E = ', energies(i + 1)
    call path%image_positions(i, image, 3 * n_atoms, stat)
    if (stat /= GPR_SUCCESS) error stop message
    if (maxval(abs(image(4:6) - product(4:6))) > 0.0d0) &
        error stop 'frozen atom moved'
  end do
  print '(a, i0, a, i0, a, i0, a, f8.4)', 'converged ', &
      merge(1, 0, path%converged()), ' certificate ', &
      report%n_certificate_calls, ' certified ', report%certified, &
      ' barrier ', report%barrier
  if (report%n_certificate_calls /= 0 .or. report%certified /= 0) error stop 1
  if (allocated(energies)) deallocate(energies)
  call path%release()
end program fortran_periodic_band
