! SPDX-License-Identifier: MIT
! Copyright (c) 2026 Theochem @ Haskoli Islands

program handle_ownership_test
  use gpr_optim
  implicit none

  type(AtomsConfig) :: atoms, copy, empty_atoms
  type(GPModel) :: model, alias, empty_model
  type(ModelConfig) :: config
  integer :: ierr, iteration

  do iteration = 1, 32
    atoms = AtomsConfig(2)
    if (.not. atoms%is_valid()) error stop 'atom constructor lost its handle'
    if (atoms%n_moving() /= 2) error stop 'incorrect atom count'
    copy = atoms
    atoms = atoms
    call atoms%release()
    if (.not. copy%is_valid()) error stop 'releasing an alias invalidates atoms'
    if (copy%n_pairtypes() /= 1) error stop 'copied atom metadata changed'

    call make_model(model)
    if (.not. model%is_valid()) error stop 'returned model lost its handle'
    alias = model
    model = model
    call model%release()
    config%max_iter = 1
    call alias%init(config, copy, ierr)
    if (ierr /= GPR_SUCCESS) error stop 'copied model cannot initialize'
    call copy%release()
    if (alias%n_lengthscales() /= 1) error stop 'model lost its configuration'

    alias = empty_model
    if (alias%is_valid()) error stop 'empty assignment retains a model'
    copy = empty_atoms
    if (copy%is_valid()) error stop 'empty assignment retains atoms'
    call alias%release()
    call copy%release()
    call check_array_finalization()
  end do

contains

  subroutine make_model(result)
    type(GPModel), intent(out) :: result
    type(GPModel) :: local

    local = GPModel(GPR_MODEL_GP)
    result = local
  end subroutine

  subroutine check_array_finalization()
    type(AtomsConfig) :: survivor
    integer :: item
    block
      type(AtomsConfig) :: group(2), copied(2)
      ! One constructor per element. A scalar function assigned to the whole
      ! array is not finalized by gfortran 13, so that form would leave one
      ! reference behind.
      do item = 1, size(group)
        group(item) = AtomsConfig(3)
      end do
      copied = group
      survivor = copied(2)
      call group(1)%release()
      if (copied(1)%n_moving() /= 3) error stop 'array alias lost its handle'
    end block
    if (survivor%n_moving() /= 3) error stop 'array finalization destroyed an alias'
  end subroutine

end program
