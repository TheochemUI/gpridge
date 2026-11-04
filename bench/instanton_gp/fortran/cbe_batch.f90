! Batch CBE (CH4+H) energy and forces.
! Linked against drivers/f90/pes/ch52008.o from i-PI 3.3.1.
! Positions are Bohr, energy is Hartree, gradients are Hartree/Bohr.
! mode = 0: energy
! mode = 1: energy and the NDER=1 Cartesian gradient left in DGSCART
! mode = 2: energy and the driver force, a 1e-5 Bohr central difference
!           of the energy (the i-PI 3.3.1 ch4hcbe force)
subroutine cbe_init() bind(c, name="cbe_init")
  implicit none
  call prepot()
end subroutine

subroutine cbe_energies(n, x, e) bind(c, name="cbe_energies")
  use iso_c_binding
  implicit none
  integer(c_int), value :: n
  real(c_double), intent(in) :: x(18, n)
  real(c_double), intent(out) :: e(n)
  double precision :: cart(6, 3), en
  integer :: j, a, c
  do j = 1, n
    do a = 1, 6
      do c = 1, 3
        cart(a, c) = x((a - 1) * 3 + c, j)
      end do
    end do
    call ch4hpot_inter(cart, en)
    e(j) = en
  end do
end subroutine

subroutine cbe_eval(n, x, e, g, mode) bind(c, name="cbe_eval")
  use iso_c_binding
  implicit none
  integer(c_int), value :: n, mode
  real(c_double), intent(in) :: x(18, n)
  real(c_double), intent(out) :: e(n), g(18, n)
  integer, parameter :: natom = 25, isurf = 5, jsurf = 15
  double precision :: pengygs, pengyes(isurf), pengyij(jsurf)
  double precision :: dgscart(natom, 3), descart(natom, 3, isurf)
  double precision :: dijcart(natom, 3, jsurf)
  common /usrocm/ pengygs, pengyes, pengyij, dgscart, descart, dijcart
  double precision :: cart(6, 3), en, xp(18), ep, em
  integer :: j, a, c
  double precision, parameter :: step = 1.0d-5
  do j = 1, n
    do a = 1, 6
      do c = 1, 3
        cart(a, c) = x((a - 1) * 3 + c, j)
      end do
    end do
    call ch4hpot_inter(cart, en)
    e(j) = en
    if (mode == 1) then
      do a = 1, 6
        do c = 1, 3
          g((a - 1) * 3 + c, j) = dgscart(a, c)
        end do
      end do
    else if (mode == 2) then
      do a = 1, 18
        xp = x(:, j)
        xp(a) = xp(a) + step
        call energy18(xp, ep)
        xp(a) = x(a, j) - step
        call energy18(xp, em)
        g(a, j) = (ep - em) / (2.0d0 * step)
      end do
    else
      g(:, j) = 0.0d0
    end if
  end do
end subroutine

subroutine energy18(x, e)
  implicit none
  double precision, intent(in) :: x(18)
  double precision, intent(out) :: e
  double precision :: cart(6, 3)
  integer :: a, c
  do a = 1, 6
    do c = 1, 3
      cart(a, c) = x((a - 1) * 3 + c)
    end do
  end do
  call ch4hpot_inter(cart, e)
end subroutine
