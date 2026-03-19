! SPDX-License-Identifier: MIT
! Fortran example: call gpr_optim C API via iso_c_binding.
!
! Demonstrates:
!   1. Evaluate the Muller-Brown potential
!   2. Train a GP model on sample data
!   3. Predict energy/gradient at a test point
!
! Build:
!   gfortran -c fortran_gpr.f90
!   gfortran fortran_gpr.o -L../builddir -lgpr_optim -lstdc++ -o fortran_gpr

module gpr_optim_mod
    use, intrinsic :: iso_c_binding
    implicit none

    interface
        ! Muller-Brown potential
        subroutine gpr_muller_brown(xy, E_out, G_out) bind(C)
            import :: c_double
            real(c_double), intent(in)  :: xy(2)
            real(c_double), intent(out) :: E_out
            real(c_double), intent(out) :: G_out(2)
        end subroutine

        ! LJ potential
        subroutine gpr_lj_potential(x, E_out, G_out, n_atoms, eps, sigma) bind(C)
            import :: c_double, c_int
            real(c_double), intent(in)  :: x(*)
            real(c_double), intent(out) :: E_out
            real(c_double), intent(out) :: G_out(*)
            integer(c_int), value       :: n_atoms
            real(c_double), value       :: eps, sigma
        end subroutine

        ! GP model lifecycle
        type(c_ptr) function gpr_create() bind(C)
            import :: c_ptr
        end function

        subroutine gpr_destroy(model) bind(C)
            import :: c_ptr
            type(c_ptr), value :: model
        end subroutine

        subroutine gpr_initialize(model, n_moving, n_pairtype, &
                                  jitter, max_iter) bind(C)
            import :: c_ptr, c_int, c_double
            type(c_ptr), value    :: model
            integer(c_int), value :: n_moving, n_pairtype, max_iter
            real(c_double), value :: jitter
        end subroutine

        subroutine gpr_train(model, R, E, G, n_obs, n_coords) bind(C)
            import :: c_ptr, c_int, c_double
            type(c_ptr), value    :: model
            real(c_double), intent(in) :: R(*), E(*), G(*)
            integer(c_int), value :: n_obs, n_coords
        end subroutine

        subroutine gpr_predict(model, R_query, E_out, G_out, n_coords) bind(C)
            import :: c_ptr, c_int, c_double
            type(c_ptr), value         :: model
            real(c_double), intent(in) :: R_query(*)
            real(c_double), intent(out):: E_out
            real(c_double), intent(out):: G_out(*)
            integer(c_int), value      :: n_coords
        end subroutine
    end interface
end module gpr_optim_mod

program fortran_gpr_example
    use gpr_optim_mod
    use, intrinsic :: iso_c_binding
    implicit none

    real(c_double) :: xy(2), E, G(2)
    real(c_double) :: x_lj(6), E_lj, G_lj(6)

    ! --- Muller-Brown potential ---
    xy = [-0.558224d0, 1.441726d0]  ! minimum 1
    call gpr_muller_brown(xy, E, G)
    write(*,'(A,F10.4)') 'Muller-Brown at minimum 1: E = ', E
    write(*,'(A,2F10.6)') '  Gradient: ', G(1), G(2)

    xy = [0.623499d0, 0.028038d0]  ! minimum 2
    call gpr_muller_brown(xy, E, G)
    write(*,'(A,F10.4)') 'Muller-Brown at minimum 2: E = ', E

    ! --- LJ potential ---
    x_lj = [0.0d0, 0.0d0, 0.0d0, 1.122462d0, 0.0d0, 0.0d0]  ! LJ minimum
    call gpr_lj_potential(x_lj, E_lj, G_lj, 2, 1.0d0, 1.0d0)
    write(*,'(A,F10.6)') 'LJ at minimum: E = ', E_lj
    write(*,'(A,F10.6)') '  Max gradient: ', maxval(abs(G_lj))

    write(*,'(A)') 'Fortran interop works!'
end program fortran_gpr_example
