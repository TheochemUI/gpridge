! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers

! The surrogate trained on Hessians through the raw interfaces, on a Morse
! diatomic along z.
program hessian_surrogate_test
  use, intrinsic :: iso_c_binding
  use gpridge
  implicit none

  type(c_ptr) :: hgp
  integer(c_int), parameter :: types(2) = [1_c_int, 1_c_int]
  integer(c_size_t), parameter :: none = 0_c_size_t, one = 1_c_size_t
  integer(c_size_t), parameter :: six = 6_c_size_t, full = 36_c_size_t
  real(c_double) :: x(6), e(1), g(6), found(1), likelihood, signal
  real(c_double), target :: h(6, 6), found_g(6), found_h(6, 6), deviation(1)
  real(c_double), target :: scales(1)
  integer(c_int) :: count

  hgp = c_gpr_hgp_create(types, 2_c_size_t)
  if (.not. c_associated(hgp)) error stop 'create failed'
  if (c_gpr_hgp_n_observations(hgp) /= 0) error stop 'fresh count'
  if (c_gpr_hgp_fit_checked(hgp, 1_c_int, likelihood) /= GPR_ERR_NOT_TRAINED) &
      error stop 'fit without observations'

  call bond(1.2_c_double)
  call add(c_loc(h), full)
  call bond(1.7_c_double)
  call add(c_loc(h), full)
  call bond(1.45_c_double)
  call add(c_null_ptr, none)
  if (c_gpr_hgp_n_observations(hgp) /= 3) error stop 'count'
  if (c_gpr_hgp_fit_checked(hgp, 1_c_int, likelihood) /= GPR_SUCCESS) &
      error stop 'fit failed'
  if (c_gpr_hgp_get_hyperparameters_checked(hgp, c_loc(scales), one, count, &
      signal) /= GPR_SUCCESS) error stop 'hyperparameters failed'
  if (count /= 1 .or. scales(1) <= 0.0_c_double .or. &
      signal <= 0.0_c_double) error stop 'hyperparameters'

  call bond(1.55_c_double)
  if (c_gpr_hgp_predict_checked(hgp, x, six, 1_c_int, 6_c_int, found, one, &
      c_loc(found_g), six, c_loc(found_h), full, c_loc(deviation), one) &
      /= GPR_SUCCESS) error stop 'predict failed'
  if (abs(found(1) - e(1)) > 1e-4_c_double) error stop 'energy'
  if (maxval(abs(found_g - g)) > 1e-3_c_double) error stop 'gradient'
  if (maxval(abs(found_h - h)) > 1e-2_c_double) error stop 'hessian'
  if (deviation(1) < 0.0_c_double) error stop 'deviation'
  if (c_gpr_hgp_predict_checked(hgp, x, six, 1_c_int, 6_c_int, found, one, &
      c_null_ptr, none, c_null_ptr, none, c_null_ptr, none) /= GPR_SUCCESS) &
      error stop 'energy alone'
  call c_gpr_hgp_destroy(hgp)
  print '(a)', 'hessian surrogate: ok'

contains

  subroutine bond(r)
    real(c_double), intent(in) :: r
    real(c_double) :: u, slope, k(3)
    integer :: i
    u = exp(-(r - 1.4_c_double))
    slope = 0.34_c_double * (u - u * u)
    k = [slope / r, slope / r, 0.34_c_double * (2.0_c_double * u * u - u)]
    x = 0.0_c_double
    x(6) = r
    e = 0.17_c_double * (u * u - 2.0_c_double * u)
    g = 0.0_c_double
    g(3) = -slope
    g(6) = slope
    h = 0.0_c_double
    do i = 1, 3
      h(i, i) = k(i)
      h(i + 3, i + 3) = k(i)
      h(i, i + 3) = -k(i)
      h(i + 3, i) = -k(i)
    end do
  end subroutine

  subroutine add(hessian, length)
    type(c_ptr), intent(in) :: hessian
    integer(c_size_t), intent(in) :: length
    real(c_double), parameter :: exact = 0.0_c_double
    if (c_gpr_hgp_observe_checked(hgp, x, six, e, one, g, six, hessian, &
        length, 1_c_int, 6_c_int, exact, exact, exact) /= GPR_SUCCESS) &
        error stop 'observe failed'
  end subroutine

end program
