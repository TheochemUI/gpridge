! SPDX-License-Identifier: MIT
! Fortran example: GP model training and prediction via gpr_optim module.
!
! Demonstrates:
!   1. Evaluate analytical potentials (Muller-Brown, LJ)
!   2. Train a GP model on Lennard-Jones dimer data
!   3. Predict energy/gradient at test points
!   4. Query hyperparameters and variance
!
! Build:
!   gfortran -c fortran/gpr_optim.f90 -o gpr_optim.o
!   gfortran examples/fortran_gpr.f90 gpr_optim.o -L builddir -lgpr_optim \
!            -lstdc++ -o fortran_gpr

program fortran_gpr_example
  use gpr_optim
  use, intrinsic :: iso_c_binding
  implicit none

  real(c_double) :: xy(2), E, G(2)
  real(c_double) :: x_lj(6), E_lj, G_lj(6)

  ! GP model objects
  type(GPModel)     :: model
  type(AtomsConfig) :: atoms
  type(ModelConfig)  :: cfg

  ! Training data: four dimer separations, two atoms in three dimensions
  integer, parameter :: n_obs = 4, n_coords = 6
  real(c_double) :: R_train(n_obs * n_coords)
  real(c_double) :: E_train(n_obs)
  real(c_double) :: G_train(n_obs * n_coords)

  ! Prediction
  real(c_double) :: R_query(n_coords), E_pred, G_pred(n_coords)
  real(c_double) :: var_E, var_G(n_coords)

  real(c_double), parameter :: separations(n_obs) = [1.0d0, 1.1d0, 1.3d0, 1.5d0]
  integer :: i, first, last, nls, ierr

  ! =================================================================
  ! 1. Analytical potentials
  ! =================================================================
  write(*,'(A)') '=== Analytical Potentials ==='

  ! Muller-Brown at minimum 1
  xy = [-0.558224d0, 1.441726d0]
  call gpr_muller_brown_energy(xy, E, G)
  write(*,'(A,F10.4)')    'Muller-Brown min 1: E = ', E
  write(*,'(A,2ES12.4)')  '  Gradient: ', G(1), G(2)

  ! LJ at equilibrium
  x_lj = [0.0d0, 0.0d0, 0.0d0, 1.122462d0, 0.0d0, 0.0d0]
  call gpr_lj_energy(x_lj, 2, 1.0d0, 1.0d0, E_lj, G_lj)
  write(*,'(A,F10.6)')    'LJ at equilibrium: E = ', E_lj
  write(*,'(A,ES10.2)')   '  Max |grad|: ', maxval(abs(G_lj))
  write(*,*)

  ! =================================================================
  ! 2. Generate training data from Lennard-Jones dimers
  ! =================================================================
  write(*,'(A)') '=== GP Training ==='

  do i = 1, n_obs
    first = n_coords * (i - 1) + 1
    last = n_coords * i
    R_train(first:last) = [0.0d0, 0.0d0, 0.0d0, separations(i), 0.0d0, 0.0d0]
    call gpr_lj_energy(R_train(first:last), 2, 1.0d0, 1.0d0, &
                       E_train(i), G_train(first:last))
  end do

  write(*,'(A,I0,A)') 'Generated ', n_obs, ' training points'

  ! =================================================================
  ! 3. Create and train GP
  ! =================================================================
  atoms = AtomsConfig(2)
  model = GPModel(GPR_MODEL_GP)

  cfg%max_iter = 200
  cfg%report_level = 0
  call model%init(cfg, atoms, ierr)
  if (ierr /= GPR_SUCCESS) then
    write(*,'(A,I0)') 'init failed: ', ierr
    stop 1
  end if

  call model%train(R_train, E_train, G_train, n_obs, n_coords, ierr)
  if (ierr /= GPR_SUCCESS) then
    write(*,'(A,I0)') 'train failed: ', ierr
    stop 1
  end if

  write(*,'(A,I0,A)') 'Trained GP on ', model%n_observations(), ' observations'

  ! Query hyperparameters
  nls = model%n_lengthscales()
  write(*,'(A,I0)') 'Number of lengthscales: ', nls
  if (nls > 0) then
    block
      real(c_double) :: ls(nls)
      call model%get_lengthscales(ls)
      write(*,'(A)', advance='no') 'Lengthscales: '
      do i = 1, nls
        write(*,'(F8.4)', advance='no') ls(i)
      end do
      write(*,*)
    end block
  end if

  block
    real(c_double) :: ms2
    call model%get_magn_sigma2(ms2)
    write(*,'(A,ES10.3)') 'magnSigma2: ', ms2
  end block
  write(*,*)

  ! =================================================================
  ! 4. Predict at test points
  ! =================================================================
  write(*,'(A)') '=== GP Predictions ==='

  ! Test at a separation between training configurations
  R_query = [0.0d0, 0.0d0, 0.0d0, 1.2d0, 0.0d0, 0.0d0]
  call model%predict(R_query, E_pred, G_pred, n_coords, ierr)
  call model%predict_variance(R_query, var_E, var_G, n_coords, ierr)

  ! True value for comparison
  call gpr_lj_energy(R_query, 2, 1.0d0, 1.0d0, E_lj, G_lj)

  write(*,'(A,6F8.4)')    'Query point: ', R_query
  write(*,'(A,F10.4)')    '  GP energy:   ', E_pred
  write(*,'(A,F10.4)')    '  True energy: ', E_lj
  write(*,'(A,ES10.3)')   '  Energy var:  ', var_E
  write(*,'(A,6ES10.3)')  '  GP gradient: ', G_pred
  write(*,'(A,6ES10.3)')  '  True gradient:', G_lj
  write(*,*)

  ! Training observations are reproduced within the configured noise and jitter.
  R_query = R_train(1:n_coords)
  call model%predict(R_query, E_pred, G_pred, n_coords, ierr)
  call model%predict_variance(R_query, var_E, var_G, n_coords, ierr)

  write(*,'(A,6F8.4)')    'At training point: ', R_query
  write(*,'(A,F10.4)')    '  GP energy:  ', E_pred
  write(*,'(A,F10.4)')    '  True energy:', E_train(1)
  write(*,'(A,ES10.3)')   '  Energy var: ', var_E
  write(*,*)

  call model%release()
  call atoms%release()


end program fortran_gpr_example
