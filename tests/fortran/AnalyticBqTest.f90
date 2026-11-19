! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers
!
! Exercises the stateless analytic quadrature interfaces of ABI 1.18.

program analytic_bq_test
  use, intrinsic :: iso_c_binding
  use gpr_optim
  implicit none

  call test_mixture_rule()
  call test_lattice()
  call test_derivative_integral()
  print *, 'analytic_bq_test passed'

contains

  subroutine require(ok, message)
    logical, intent(in) :: ok
    character(*), intent(in) :: message
    if (.not. ok) error stop message
  end subroutine

  subroutine test_mixture_rule()
    integer(c_int) :: count, status
    real(c_double), allocatable, target :: multipliers(:), weights(:)
    real(c_double), target :: bound
    status = c_gpr_bq_matern_mixture_rule_checked(2.5d0, 0.0d0, count, &
        c_null_ptr, 0_c_size_t, c_null_ptr, 0_c_size_t, c_null_ptr)
    call require(status == GPR_SUCCESS .and. count > 0, 'mixture count')
    allocate(multipliers(count), weights(count))
    status = c_gpr_bq_matern_mixture_rule_checked(2.5d0, 0.0d0, count, &
        c_loc(multipliers), int(count, c_size_t), c_loc(weights), &
        int(count, c_size_t), c_loc(bound))
    call require(status == GPR_SUCCESS, 'mixture rule')
    call require(abs(sum(weights) - 1.0d0) < 1.0d-12, 'weights are normalised')
    call require(bound >= 0.0d0, 'error bound is nonnegative')
    status = c_gpr_bq_matern_mixture_rule_checked(0.5d0, 0.0d0, count, &
        c_null_ptr, 0_c_size_t, c_null_ptr, 0_c_size_t, c_null_ptr)
    call require(status == GPR_ERR_INVALID_ARG, 'nu = 1/2 is refused')
  end subroutine

  subroutine test_lattice()
    real(c_double) :: shape(3), values(101), scale, mean, variance
    integer(c_int) :: z(3), status
    real(c_double), target :: log_ml
    shape = 0.5d0
    status = c_gpr_bq_lattice_generating_vector_checked(101_c_int, 3_c_int, &
        2_c_int, shape, 3_c_size_t, z, 3_c_size_t)
    call require(status == GPR_SUCCESS .and. z(1) == 1, 'generating vector')
    values = 3.0d0
    scale = 1.0d0
    status = c_gpr_bq_lattice_integrate_checked(101_c_int, 3_c_int, z, &
        3_c_size_t, c_null_ptr, 0_c_size_t, 2_c_int, shape, 3_c_size_t, &
        scale, 1.0d-8, 1_c_int, 0_c_int, values, 101_c_size_t, mean, &
        variance, c_loc(log_ml))
    call require(status == GPR_SUCCESS, 'lattice integral')
    call require(abs(mean - 3.0d0) < 1.0d-10, 'constant integrand')
  end subroutine

  subroutine test_derivative_integral()
    real(c_double) :: lengthscales(2), magn, lower(2), upper(2), x(8), y(4)
    real(c_double) :: mean, variance
    integer(c_int) :: status
    lengthscales = 0.8d0
    magn = 1.0d0
    lower = 0.0d0
    upper = 1.0d0
    ! Row-major corners of the unit square.
    x = [0.0d0, 0.0d0, 1.0d0, 0.0d0, 0.0d0, 1.0d0, 1.0d0, 1.0d0]
    y = 2.0d0
    status = c_gpr_bq_derivative_integrate_checked(GPR_BQ_KERNEL_SE, &
        GPR_BQ_MEASURE_UNIFORM_BOX, 2_c_int, lengthscales, 2_c_size_t, magn, &
        lower, 2_c_size_t, upper, 2_c_size_t, 0_c_int, 0_c_int, x, &
        8_c_size_t, c_null_ptr, 0_c_size_t, y, 4_c_size_t, c_null_ptr, &
        0_c_size_t, 4_c_int, mean, variance, c_null_ptr, 0_c_size_t)
    call require(status == GPR_SUCCESS, 'derivative integral')
    call require(abs(mean - 2.0d0) < 1.0d-8 .and. variance >= 0.0d0, &
        'constant function')
    status = c_gpr_bq_derivative_integrate_checked(GPR_BQ_KERNEL_SE, &
        GPR_BQ_MEASURE_UNIFORM_BOX, 2_c_int, lengthscales, 2_c_size_t, magn, &
        lower, 2_c_size_t, upper, 2_c_size_t, 0_c_int, 0_c_int, x, &
        7_c_size_t, c_null_ptr, 0_c_size_t, y, 4_c_size_t, c_null_ptr, &
        0_c_size_t, 4_c_int, mean, variance, c_null_ptr, 0_c_size_t)
    call require(status == GPR_ERR_INVALID_ARG, 'short X is refused')
  end subroutine

end program analytic_bq_test
