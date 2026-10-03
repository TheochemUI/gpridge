! SPDX-License-Identifier: MIT
! Copyright (c) 2026 Theochem @ Haskoli Islands

program posterior_accessor_test
  use, intrinsic :: iso_c_binding
  use gpr_optim
  implicit none

  integer, parameter :: n_obs = 2
  integer, parameter :: n_coords = 6
  integer, parameter :: n_weights = n_obs * (1 + n_coords)
  real(c_double), parameter :: sentinel = 12345.0d0
  real(c_double), parameter :: jitter_init = 4.0d-4
  real(c_double), parameter :: jitter_reinit = 8.0d-4

  type(AtomsConfig) :: atoms
  type(GPModel) :: model, repeat
  type(ModelConfig) :: config
  real(c_double) :: R(n_obs * n_coords), E(n_obs), G(n_obs * n_coords)
  real(c_double) :: weights(n_weights + 2), short(n_weights - 1), empty(0)
  real(c_double) :: again(n_weights + 2), jitter
  integer :: ierr, i

  R = [0.0d0, 0.0d0, 0.0d0, 1.0d0, 0.0d0, 0.0d0, &
       0.0d0, 0.0d0, 0.0d0, 1.7d0, 0.2d0, 0.0d0]
  E = [-0.4d0, 1.25d0]
  G = [-0.2d0, 0.0d0, 0.0d0, 0.2d0, 0.0d0, 0.0d0, &
       -0.3d0, -0.1d0, 0.0d0, 0.3d0, 0.1d0, 0.0d0]

  atoms = AtomsConfig(2)
  if (.not. atoms%is_valid()) error stop 'atom constructor lost its handle'

  model = GPModel(GPR_MODEL_GP)
  jitter = sentinel
  call model%get_jitter(jitter, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'uninitialized jitter status'
  if (jitter /= sentinel) error stop 'uninitialized jitter wrote the output'

  weights = sentinel
  call model%get_alpha(weights, ierr)
  if (ierr /= GPR_ERR_NOT_TRAINED) error stop 'uninitialized alpha status'
  if (any(weights /= sentinel)) error stop 'uninitialized alpha wrote the buffer'

  config%jitter_sigma2 = jitter_init
  config%max_iter = 20
  config%report_level = 0
  call model%init(config, atoms, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'init failed'

  jitter = sentinel
  call model%get_jitter(jitter, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'initialized jitter status'
  if (jitter /= jitter_init) error stop 'jitter does not match the configuration'

  weights = sentinel
  call model%get_alpha(weights, ierr)
  if (ierr /= GPR_ERR_NOT_TRAINED) error stop 'untrained alpha status'
  if (any(weights /= sentinel)) error stop 'untrained alpha wrote the buffer'

  call model%train(R, E, G, n_obs, n_coords, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'train failed'
  if (model%n_observations() /= n_obs) error stop 'observation count changed'

  short = sentinel
  call model%get_alpha(short, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short alpha buffer status'
  if (any(short /= sentinel)) error stop 'short alpha buffer was written'

  call model%get_alpha(empty, ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'empty alpha buffer status'

  weights = sentinel
  call model%get_alpha(weights, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'alpha read failed'
  if (any(weights(1:n_weights) == sentinel)) error stop 'alpha kept the sentinel'
  if (any(weights(n_weights + 1:) /= sentinel)) error stop 'alpha wrote past its length'
  do i = 1, n_weights
    if (weights(i) /= weights(i)) error stop 'alpha is not finite'
  end do

  call model%get_jitter(jitter, ierr)
  if (ierr /= GPR_SUCCESS .or. jitter /= jitter_init) &
    error stop 'training changed the configured jitter'

  repeat = GPModel(GPR_MODEL_GP)
  call repeat%init(config, atoms, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'repeat init failed'
  call repeat%train(R, E, G, n_obs, n_coords, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'repeat train failed'
  again = sentinel
  call repeat%get_alpha(again, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'repeat alpha read failed'
  if (any(again(1:n_weights) /= weights(1:n_weights))) &
    error stop 'repeated training produced different weights'
  if (any(again(n_weights + 1:) /= sentinel)) &
    error stop 'repeat alpha wrote past its length'

  config%jitter_sigma2 = jitter_reinit
  call model%init(config, atoms, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'reinit failed'
  call model%get_jitter(jitter, ierr)
  if (ierr /= GPR_SUCCESS .or. jitter /= jitter_reinit) &
    error stop 'reinit did not replace jitter'
  weights = sentinel
  call model%get_alpha(weights, ierr)
  if (ierr /= GPR_ERR_NOT_TRAINED) error stop 'reinit left alpha readable'
  if (any(weights /= sentinel)) error stop 'reinit alpha wrote the buffer'

  call model%release()
  jitter = sentinel
  call model%get_jitter(jitter, ierr)
  if (ierr /= GPR_ERR_NULL_HANDLE) error stop 'released jitter status'
  if (jitter /= sentinel) error stop 'released jitter wrote the output'
  weights = sentinel
  call model%get_alpha(weights, ierr)
  if (ierr /= GPR_ERR_NULL_HANDLE) error stop 'released alpha status'
  if (any(weights /= sentinel)) error stop 'released alpha wrote the buffer'

end program
