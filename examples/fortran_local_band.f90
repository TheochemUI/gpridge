! SPDX-License-Identifier: MIT
! A local band on a one-atom bowl through the Fortran module.
!
!   gfortran fortran/gpr_optim.f90 fortran_local_band.f90 \
!       $(pkg-config --libs gpr_optim) -lstdc++

module bowl_oracle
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
end module bowl_oracle

program fortran_local_band
  use, intrinsic :: iso_c_binding
  use gpr_optim
  use bowl_oracle, only: oracle
  implicit none

  type(NEBConfig) :: config
  type(LocalBandConfig) :: local
  type(NEBResult) :: path
  type(NEBReport) :: report
  real(c_double) :: reactant(3), product(3)
  character(len=256) :: message
  integer :: stat

  call gpr_check_abi(stat, message)
  if (stat /= 0) then
    write (0, '(a)') trim(message)
    error stop 1
  end if
  print '(3a)', 'gpr_optim ', gpr_version_string(), ', local band'

  reactant = [0.4d0, 0.0d0, 0.0d0]
  product = [-0.2d0, 0.0d0, 0.0d0]
  config = NEBConfig()
  config%verbose = 0
  config%max_outer_iter = 2
  config%conv_tol = 1.0d0
  local = LocalBandConfig()
  local%initial_sweep = 0
  local%inner_max = 1
  local%refit_iters = 0

  call gpr_neb_search_local(oracle, reactant, product, 1, path, stat, message, &
      config=config, local=local)
  if (stat /= 0) then
    write (0, '(a)') trim(gpr_last_error_message())
    error stop 1
  end if
  call path%report(report, stat, message)
  if (stat /= 0) error stop 1
  print '(a,i0,a,i0,a,i0,a,i0)', 'images ', path%n_images(), &
      ' certificate ', report%n_certificate_calls, ' index ', report%index, &
      ' certified ', report%certified
  if (report%oracle_calls < report%oracle_calls_to_convergence + &
      report%n_certificate_calls) error stop 1
end program fortran_local_band
