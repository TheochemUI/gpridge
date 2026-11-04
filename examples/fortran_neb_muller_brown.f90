! SPDX-License-Identifier: MIT
! A nudged elastic band on the Muller-Brown surface through the Fortran
! module.
!
! Build against an installed library (gpr_optim.mod from the same compiler):
!   gfortran fortran/gpr_optim.f90 fortran_neb_muller_brown.f90 \
!       $(pkg-config --libs gpr_optim) -lstdc++

module mb_surface
  use, intrinsic :: iso_c_binding
  use gpr_optim, only: gpr_muller_brown_energy
  implicit none
contains
  !> The oracle. A failed evaluation would set a non-finite energy; the
  !> search then rejects that trial.
  subroutine oracle(n_coords, x, energy, gradient, user_data) bind(C)
    integer(c_int), value :: n_coords
    real(c_double), intent(in) :: x(n_coords)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out) :: gradient(n_coords)
    type(c_ptr), value :: user_data
    call gpr_muller_brown_energy(x, energy, gradient)
  end subroutine
end module mb_surface

program fortran_neb_muller_brown
  use, intrinsic :: iso_c_binding
  use gpr_optim
  use mb_surface, only: oracle
  implicit none

  type(NEBConfig) :: config
  type(NEBResult) :: path
  real(c_double), allocatable :: energies(:)
  character(len=256) :: message
  integer :: stat, i

  call gpr_check_abi()
  print '(4a)', 'gpr_optim ', gpr_version_string(), ', linalg ', &
      gpr_linalg_mode()

  config%mode = GPR_NEB_STANDARD
  config%verbose = 0
  config%max_outer_iter = 400
  config%conv_tol = 0.5d0

  call gpr_neb_search(oracle, [-0.558224d0, 1.441726d0], &
      [0.623499d0, 0.028038d0], 7, config, path, stat, message)
  if (stat /= GPR_SUCCESS) then
    print '(2a)', 'NEB failed: ', trim(message)
    error stop 1
  end if

  call path%energies(energies)
  do i = 1, size(energies)
    print '(a, i0, a, f9.3)', 'image ', i - 1, '  E = ', energies(i)
  end do
  print '(a, l1, a, f7.2)', 'converged ', path%converged(), &
      ', barrier ', path%barrier()
  deallocate(energies)
end program fortran_neb_muller_brown
