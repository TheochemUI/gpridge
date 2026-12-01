! SPDX-License-Identifier: MIT
module pentamer_oracle
  use, intrinsic :: iso_c_binding
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
  use gpridge, only: gpr_lj_energy, GPR_SUCCESS
  implicit none
contains
  subroutine lj(n_atoms, positions, numbers, forces, energy, noise, cell, data) bind(C)
    integer(c_long), value :: n_atoms
    real(c_double), intent(in) :: positions(3 * n_atoms)
    integer(c_int), intent(in) :: numbers(n_atoms)
    real(c_double), intent(out) :: forces(3 * n_atoms), energy
    type(c_ptr), value :: noise, cell, data
    real(c_double), pointer :: energy_noise
    integer :: stat

    if (c_associated(noise)) then
      call c_f_pointer(noise, energy_noise)
      energy_noise = 0.0_c_double
    end if
    call gpr_lj_energy(positions, int(n_atoms), 1.0_c_double, 1.0_c_double, energy, forces, stat)
    if (stat /= GPR_SUCCESS) then
      energy = ieee_value(energy, ieee_quiet_nan)
      return
    end if
    forces = -forces
  end subroutine lj
end module pentamer_oracle

program pentamer_band
  use, intrinsic :: iso_fortran_env, only: input_unit
  use, intrinsic :: iso_c_binding, only: c_double, c_int
  use gpridge
  use pentamer_oracle, only: lj
  implicit none

  integer, parameter :: n_atoms = 5, n_coords = 3 * n_atoms
  real(c_double) :: reactant(n_coords), product(n_coords)
  integer :: gp, standard, stat
  character(len=256) :: message

  read (input_unit, *) reactant
  read (input_unit, *) product
  call gpr_check_abi(stat, message)
  if (stat /= GPR_SUCCESS) error stop trim(message)
  standard = run(GPR_NEB_STANDARD, 2000, 'standard')
  gp = run(GPR_NEB_GP_OIE, 200, 'gp')
  if (gp >= standard) error stop 'GP band did not reduce oracle calls'
contains
  integer function run(mode, iterations, name) result(calls)
    integer(c_int), intent(in) :: mode
    integer, intent(in) :: iterations
    character(len=*), intent(in) :: name
    integer, parameter :: numbers(n_atoms) = 10
    type(NEBConfig) :: config
    type(NEBResult) :: band
    real(c_double), allocatable :: energies(:)
    real(c_double) :: x(n_coords), barrier
    integer :: i, unit, stat

    config = NEBConfig()
    config%mode = mode
    config%conv_tol = 0.05_c_double
    config%max_outer_iter = iterations
    config%verbose = 0
    call gpr_neb_search_potential(lj, numbers, reactant, product, 7, config, band, stat, message)
    if (stat /= GPR_SUCCESS) error stop trim(message)
    if (.not. band%converged() .or. band%n_images() /= 9) error stop 'unexpected band'
    call band%energies(energies, stat, message)
    if (stat /= GPR_SUCCESS) error stop trim(message)
    barrier = band%barrier()
    if (abs(barrier - 0.6232_c_double) > 0.001_c_double) error stop 'unexpected barrier'
    open (newunit=unit, file=name // '.dat', status='replace')
    do i = 1, band%n_images()
      call band%image_positions(i - 1, x, n_coords, stat)
      if (stat /= GPR_SUCCESS) error stop 'cannot read image positions'
      write (unit, '(es25.16,15(1x,es25.16))') energies(i), x
    end do
    close (unit)
    calls = band%oracle_calls()
    print '(a,f6.4,a,i0,a)', name // ': barrier ', barrier, ' eV, ', calls, ' oracle calls'
  end function run
end program pentamer_band
