! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers
!
! The Fortran surface added with C ABI 1.2 and the calls bound with it: an
! LJ adatom hops between neighbouring hollows of a frozen 5 x 4 layer
! through gpr_neb_search_gp and gpr_ocineb_search, which converge on the
! bridge saddle in fewer oracle calls than plain climbing-image NEB; an
! atoms configuration with frozen atoms, types and atomic numbers; full
! and batch GP predictions; gpr_neb_search_potential; the status,
! version and introspection calls.

module gp_neb_test_callbacks
  use, intrinsic :: iso_c_binding
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use gpr_optim
  implicit none

  integer, parameter :: nx = 5, ny = 4
  integer, parameter :: n_frozen = nx * ny, n_atoms = n_frozen + 1
  real(c_double), parameter :: spacing = 1.122462048309373d0
  real(c_double), parameter :: barrier_length = 3.0d0
  real(c_double) :: layer(3 * n_frozen)
  real(c_double) :: layer_energy = 0.0d0
  integer :: oracle_calls = 0
  !> Evaluations that returned a non-finite energy.
  integer :: nonfinite_calls = 0

contains

  subroutine build_layer()
    real(c_double) :: g(3 * n_frozen)
    integer :: i, j, k
    do j = 0, ny - 1
      do i = 0, nx - 1
        k = 3 * (j * nx + i)
        layer(k + 1:k + 3) = [i * spacing, j * spacing, 0.0d0]
      end do
    end do
    call gpr_lj_energy(layer, n_frozen, 1.0d0, 1.0d0, layer_energy, g)
  end subroutine

  ! Interaction energy of the adatom with the layer, every atom's gradient.
  subroutine system_energy(x, energy, gradient)
    real(c_double), intent(in) :: x(3 * n_atoms)
    real(c_double), intent(out) :: energy, gradient(3 * n_atoms)
    call gpr_lj_energy(x, n_atoms, 1.0d0, 1.0d0, energy, gradient)
    energy = energy - layer_energy
  end subroutine

  subroutine full_oracle(n_coords, positions, energy, gradient, user_data) &
      bind(C)
    integer(c_int), value :: n_coords
    real(c_double), intent(in) :: positions(n_coords)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out) :: gradient(n_coords)
    type(c_ptr), value :: user_data
    oracle_calls = oracle_calls + 1
    call system_energy(positions, energy, gradient)
    if (.not. ieee_is_finite(energy)) nonfinite_calls = nonfinite_calls + 1
  end subroutine

  ! The adatom alone in the fixed layer.
  subroutine adatom_oracle(n_coords, positions, energy, gradient, user_data) &
      bind(C)
    integer(c_int), value :: n_coords
    real(c_double), intent(in) :: positions(n_coords)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out) :: gradient(n_coords)
    type(c_ptr), value :: user_data
    real(c_double) :: x(3 * n_atoms), g(3 * n_atoms)
    oracle_calls = oracle_calls + 1
    x(1:3 * n_frozen) = layer
    x(3 * n_frozen + 1:) = positions(1:3)
    call system_energy(x, energy, g)
    gradient(1:3) = g(3 * n_frozen + 1:)
  end subroutine

  ! Harmonic well at the origin. Used to run the default GP mode.
  subroutine spring_oracle(n_coords, positions, energy, gradient, user_data) &
      bind(C)
    integer(c_int), value :: n_coords
    real(c_double), intent(in) :: positions(n_coords)
    real(c_double), intent(out) :: energy
    real(c_double), intent(out) :: gradient(n_coords)
    type(c_ptr), value :: user_data
    integer :: i
    energy = 0.0d0
    do i = 1, n_coords
      gradient(i) = positions(i)
      energy = energy + 0.5d0 * positions(i) * positions(i)
    end do
  end subroutine

  ! E(r) = d**4 / 4 - d**2 / 2, d = r - barrier_length: a maximum at d = 0.
  subroutine bond_force(n, positions, atomic_nrs, forces, energy, variance, &
      box, user_data) bind(C)
    integer(c_long), value :: n
    real(c_double), intent(in) :: positions(3 * n)
    integer(c_int), intent(in) :: atomic_nrs(n)
    real(c_double), intent(out) :: forces(3 * n)
    real(c_double), intent(out) :: energy
    type(c_ptr), value :: variance, box, user_data
    real(c_double) :: delta(3), r, d, scale
    delta = positions(4:6) - positions(1:3)
    r = norm2(delta)
    d = r - barrier_length
    energy = 0.25d0 * d**4 - 0.5d0 * d**2
    scale = -(d**3 - d) / r
    forces(1:3) = -scale * delta
    forces(4:6) = scale * delta
    oracle_calls = oracle_calls + 1
  end subroutine

  subroutine relax_adatom(adatom)
    real(c_double), intent(inout) :: adatom(3)
    real(c_double) :: x(3 * n_atoms), g(3 * n_atoms), e
    integer :: it
    x(1:3 * n_frozen) = layer
    do it = 1, 40000
      x(3 * n_frozen + 1:) = adatom
      call system_energy(x, e, g)
      ! Step, then test, as CapiGpNebTest.c does: both tests start their
      ! bands from the same hollow.
      adatom = adatom - 0.004d0 * g(3 * n_frozen + 1:)
      if (sum(g(3 * n_frozen + 1:)**2) < 1.0d-20) exit
    end do
  end subroutine

end module gp_neb_test_callbacks

program gp_neb_test
  use, intrinsic :: iso_c_binding
  use gpr_optim
  use gp_neb_test_callbacks
  use gp_neb_call_contract, only: expected_backend_name, &
      measured_gp_oie_calls, measured_ocineb_calls
  implicit none

  integer, parameter :: n_images = 5
  type(AtomsConfig) :: atoms, typed
  type(GPModel) :: model
  type(ModelConfig) :: model_config
  type(NEBConfig) :: plain_config, gp_config
  type(NEBResult) :: path
  type(NEBReport) :: report
  real(c_double) :: hollow_a(3), hollow_b(3), saddle(3)
  real(c_double) :: initial(3 * n_atoms), final_state(3 * n_atoms)
  real(c_double) :: image(3 * n_atoms), plain_barrier, plain_saddle_energy
  real(c_double) :: hop, plain_force
  real(c_double), allocatable :: plain_energies(:)
  real(c_double) :: R(12), E(2), G(12), query(12)
  real(c_double) :: e1, g1(6), ve1, vg1(6), be(2), bg(12), bve(2), bvg(12)
  logical :: frozen(n_atoms)
  character(len=256) :: message
  integer :: plain_calls, plain_band_calls, stat, major, minor, patch

  ! Version, ABI, status and introspection.
  call gpr_check_abi()

  ! The pins hold for the reproducible mode. Select it instead of relying
  ! on the default. Selecting a mode reapplies the configured thread count,
  ! so the count of OMP_NUM_THREADS is configured after it.
  call gpr_set_linalg_mode('reproducible', stat, message)
  if (stat /= GPR_SUCCESS) error stop 'reproducible mode'
  if (gpr_linalg_mode() /= 'reproducible') error stop 'linalg mode name'
  call gpr_set_linalg_threads(omp_threads(), stat, message)
  if (stat /= GPR_SUCCESS) error stop 'linalg threads'
  if (gpr_backend_name() /= expected_backend_name) error stop 'backend selection'
  call gpr_version_components(major, minor, patch)
  if (gpr_version_string() /= int_string(major) // '.' // int_string(minor) &
      // '.' // int_string(patch)) error stop 'version components'
  call gpr_abi_version(major, minor)
  if (major /= GPR_C_ABI_MAJOR .or. minor < GPR_C_ABI_MINOR) &
      error stop 'ABI version'
  if (gpr_status_name(GPR_ERR_ORACLE) /= 'GPR_ERR_ORACLE') &
      error stop 'status name'
  if (gpr_status_name(12345) /= 'GPR_ERR_UNKNOWN') error stop 'unknown status'
  if (len(gpr_backend_name()) == 0) error stop 'backend name'
  if (gpr_omp_max_threads() < 1) error stop 'OpenMP threads'
  if (.not. gpr_mpi_initialized()) then
    if (gpr_mpi_world_rank() /= 0 .or. gpr_mpi_world_size() /= 1) &
        error stop 'MPI rank and size without MPI'
  end if
  print '(a, a, a, l1, a, i0)', 'backend ', gpr_backend_name(), &
      ', requires MPI ', gpr_backend_requires_mpi(), ', threads ', &
      gpr_omp_max_threads()

  ! Atoms with frozen atoms, types and atomic numbers.
  typed = AtomsConfig(4, is_frozen=[.false., .true., .false., .true.], &
      atom_types=[0, 1, 0, 1], atomic_nrs=[1, 29, 1, 29])
  if (.not. typed%is_valid()) error stop 'typed atoms'
  if (typed%n_moving() /= 2) error stop 'typed atoms moving count'
  if (typed%n_pairtypes() /= 3) error stop 'typed atoms pair types'
  typed = AtomsConfig(3, is_frozen=[.true.], stat=stat, errmsg=message)
  if (stat /= GPR_ERR_INVALID_ARG) error stop 'short is_frozen accepted'
  if (typed%is_valid()) error stop 'short is_frozen made atoms'
  typed = AtomsConfig(2, actdist_fro=-1.0d0, stat=stat, errmsg=message)
  if (stat /= GPR_ERR_INVALID_ARG) error stop 'negative actdist accepted'
  if (gpr_last_status() /= GPR_ERR_INVALID_ARG) error stop 'last status'
  if (index(message, 'actdist_fro') == 0) error stop 'actdist message'

  ! Full and batch predictions of a GP on two LJ dimer observations.
  R = 0.0d0
  R(4) = 1.1d0
  R(10) = 1.4d0
  R(11) = 0.1d0
  call gpr_lj_energy(R(1:6), 2, 1.0d0, 1.0d0, E(1), G(1:6))
  call gpr_lj_energy(R(7:12), 2, 1.0d0, 1.0d0, E(2), G(7:12))
  typed = AtomsConfig(2)
  model = GPModel(GPR_MODEL_GP)
  if (model%model_type() /= GPR_MODEL_GP) error stop 'model type'
  model_config = ModelConfig()
  model_config%max_iter = 40
  call model%init(model_config, typed, stat)
  if (stat /= GPR_SUCCESS) error stop 'model init'
  call model%train(R, E, G, 2, 6, stat)
  if (stat /= GPR_SUCCESS) error stop 'model train'
  query = 0.0d0
  query(4) = 1.25d0
  query(10) = 1.3d0
  call model%predict_full(query, e1, g1, ve1, vg1, 6, stat)
  if (stat /= GPR_SUCCESS) error stop 'predict_full'
  call model%predict_batch(query, be, bg, 2, 6, stat, var_E=bve, var_G=bvg)
  if (stat /= GPR_SUCCESS) error stop 'predict_batch'
  if (be(1) /= e1 .or. bve(1) /= ve1) error stop 'batch row 1 energy'
  if (any(bg(1:6) /= g1) .or. any(bvg(1:6) /= vg1)) error stop 'batch row 1'
  call model%predict_full(query(7:12), e1, g1, ve1, vg1, 6, stat)
  if (be(2) /= e1 .or. any(bg(7:12) /= g1)) error stop 'batch row 2'
  call model%predict_batch(query, be, bg, 2, 6, stat)
  if (stat /= GPR_SUCCESS .or. be(2) /= e1) error stop 'batch without variance'
  call model%release()
  call typed%release()

  ! A NEB over a force callback: the quartic bond barrier of height 1/4.
  oracle_calls = 0
  plain_config = NEBConfig()
  plain_config%mode = GPR_NEB_STANDARD
  plain_config%verbose = 0
  plain_config%use_idpp = 0
  plain_config%max_outer_iter = 2000
  call gpr_neb_search_potential(bond_force, [1, 1], &
      [0.0d0, 0.0d0, 0.0d0, 0.0d0, 0.0d0, barrier_length - 1.0d0], &
      [0.0d0, 0.0d0, 0.0d0, 0.0d0, 0.0d0, barrier_length + 1.0d0], 5, &
      plain_config, path, stat, message)
  if (stat /= GPR_SUCCESS) error stop 'potential NEB failed'
  if (.not. path%converged()) error stop 'potential NEB not converged'
  if (abs(path%barrier() - 0.25d0) > 0.01d0) error stop 'bond barrier'
  call path%image_positions(path%max_energy_image(), image(1:6), 6)
  if (abs(norm2(image(4:6) - image(1:3)) - barrier_length) > 0.05d0) &
      error stop 'bond saddle'
  call path%release()

  ! Two coordinates do not name an atom, so a GP mode is still refused.
  plain_config%mode = GPR_NEB_GP_OIE
  call gpr_neb_search(adatom_oracle, [0.0d0, 0.0d0], [1.0d0, 0.0d0], 1, &
      plain_config, path, stat, message)
  if (stat /= GPR_ERR_INVALID_ARG) error stop 'GP mode on a non-atomic length'
  if (index(message, 'gpr_neb_search_gp') == 0) error stop 'GP mode message'
  ! NEBConfig() is GPR_NEB_GP_OIE. A two-atom length of that default runs.
  plain_config = NEBConfig()
  plain_config%verbose = 0
  plain_config%max_outer_iter = 3
  plain_config%conv_tol = 1.0d0
  call gpr_neb_search(spring_oracle, &
      [0.0d0, 0.0d0, 0.0d0, 0.4d0, 0.0d0, 0.0d0], &
      [0.0d0, 0.0d0, 0.0d0, 0.6d0, 0.0d0, 0.0d0], 2, plain_config, path, &
      stat, message)
  if (stat /= GPR_SUCCESS) error stop 'defaults plus search'
  call path%report(report)
  if (report%gp_used /= 1) error stop 'default search did not use a GP'
  call path%release()
  plain_config = NEBConfig()
  plain_config%mode = GPR_NEB_STANDARD
  plain_config%verbose = 0
  plain_config%use_idpp = 0
  plain_config%max_outer_iter = 2000
  plain_config%climbing_image = 1
  plain_config%conv_tol = 0.05d0

  ! The adatom hop: relaxed hollow A and its mirror image across x = 2a.
  call build_layer()
  hollow_a = [1.5d0 * spacing, 1.5d0 * spacing, 0.8d0]
  call relax_adatom(hollow_a)
  hollow_b = [4.0d0 * spacing - hollow_a(1), hollow_a(2), hollow_a(3)]
  initial(1:3 * n_frozen) = layer
  initial(3 * n_frozen + 1:) = hollow_a
  final_state(1:3 * n_frozen) = layer
  final_state(3 * n_frozen + 1:) = hollow_b

  oracle_calls = 0
  call gpr_neb_search(adatom_oracle, hollow_a, hollow_b, n_images, &
      plain_config, path, stat, message)
  if (stat /= GPR_SUCCESS) error stop 'plain adatom NEB failed'
  if (.not. path%converged()) error stop 'plain adatom NEB not converged'
  plain_calls = oracle_calls
  plain_barrier = path%barrier()
  call path%image_positions(path%max_energy_image(), saddle, 3)
  call path%report(report)
  call path%energies(plain_energies, stat, message)
  if (stat /= GPR_SUCCESS) error stop 'plain energies'
  plain_saddle_energy = plain_energies(path%max_energy_image() + 1)
  hop = norm2(hollow_b - hollow_a)
  call moving_atom_force(saddle, plain_force)
  if (report%gp_used /= 0) error stop 'plain NEB reports a GP'
  if (report%callback_calls /= plain_calls) error stop 'plain call count'
  ! Every rank's evaluations. Under MPI the ranks share out the images,
  ! and the callbacks of one rank are that rank's share.
  plain_band_calls = int(report%oracle_calls)
  if (gpr_mpi_world_size() == 1 .and. plain_band_calls /= plain_calls) &
      error stop 'plain band call count'
  if (report%converged /= 1) error stop 'plain band not converged'
  if (report%convergence_status /= GPR_NEB_FORCE_TOLERANCE) &
      error stop 'plain band missed the force threshold'
  if (plain_force > plain_config%conv_tol) error stop 'plain force threshold'
  print '(a, f8.4, a, i0, a)', 'plain CI-NEB barrier ', plain_barrier, &
      ' after ', plain_band_calls, ' oracle calls'

  frozen = .true.
  frozen(n_atoms) = .false.
  atoms = AtomsConfig(n_atoms, is_frozen=frozen)
  if (atoms%n_moving() /= 1) error stop 'adatom atoms'
  gp_config = NEBConfig()
  gp_config%mode = GPR_NEB_GP_OIE
  gp_config%verbose = 0
  gp_config%use_idpp = 0
  gp_config%climbing_image = 1
  gp_config%conv_tol = 0.05d0
  gp_config%max_outer_iter = 150

  oracle_calls = 0
  call gpr_neb_search_gp(full_oracle, atoms, initial, final_state, n_images, &
      gp_config, path, stat, message)
  if (stat /= GPR_SUCCESS) error stop 'GP NEB failed'
  call check_gp_band('GP-OIE NEB', measured_gp_oie_calls)

  oracle_calls = 0
  call gpr_ocineb_search(full_oracle, atoms, initial, final_state, n_images, &
      gp_config, path, stat, message, oci=OCINEBConfig())
  if (stat /= GPR_SUCCESS) error stop 'OCINEB failed'
  call check_gp_band('OCINEB', measured_ocineb_calls)

  ! GP entry points refuse a non-GP mode and a short coordinate array.
  call gpr_neb_search_gp(full_oracle, atoms, initial, final_state, n_images, &
      plain_config, path, stat, message)
  if (stat /= GPR_ERR_INVALID_ARG) error stop 'GP NEB accepted Standard'
  call gpr_neb_search_gp(full_oracle, atoms, initial(4:), final_state(4:), &
      n_images, gp_config, path, stat, message)
  if (stat /= GPR_ERR_INVALID_ARG) error stop 'GP NEB accepted short arrays'
  if (path%is_valid()) error stop 'failed GP NEB returned a path'

  deallocate(plain_energies)
  print '(a)', 'fortran GP NEB test passed'

contains

  ! Oracle force norm of the one moving atom. The band stops on
  ! MAX_FORCE_ON_ATOM, and fixed atoms are masked out of that norm.
  subroutine moving_atom_force(adatom, force)
    real(c_double), intent(in) :: adatom(3)
    real(c_double), intent(out) :: force
    real(c_double) :: x(3 * n_atoms), g(3 * n_atoms), energy

    x(1:3 * n_frozen) = layer
    x(3 * n_frozen + 1:) = adatom
    call system_energy(x, energy, g)
    force = norm2(g(3 * n_frozen + 1:))
  end subroutine

  subroutine check_gp_band(label, measured_calls)
    character(len=*), intent(in) :: label
    integer, intent(in) :: measured_calls
    real(c_double) :: x(3 * n_atoms), adatom(3), force, energy_tol
    real(c_double) :: e_saddle, identity_tol
    real(c_double), allocatable :: energies(:)
    integer :: calls
    ! The barrier is a difference of two stored energies. Two units in
    ! the last place of each operand cover that rounding.
    integer, parameter :: barrier_difference_ulps = 4
    ! The floor is the measured count. Three calls is the slack. A floor
    ! below the measured count is only for a configuration that actually
    ! moves.
    integer, parameter :: call_slack = 3

    call path%report(report, stat)
    if (stat /= GPR_SUCCESS) error stop 'report failed'
    ! Every rank's evaluations, band and dimer bursts together. The
    ! callbacks of one rank are that rank's share.
    calls = int(report%oracle_calls + report%dimer_oracle_calls)
    print '(2a, f8.4, a, i0, a, i0, a, i0, a)', label, ': barrier ', &
        report%barrier, ' after ', calls, ' oracle calls (measured ', &
        measured_calls, ', plain ', plain_band_calls, ')'
    print '(a, i0, a, i0, a, i0, a)', '  ', report%hyperparameter_refits, &
        ' refits, ', report%mmf_bursts, ' bursts, ', &
        report%dimer_oracle_calls, ' dimer calls'
    if (report%converged /= 1) error stop 'GP band not converged'
    if (report%convergence_status /= GPR_NEB_FORCE_TOLERANCE) &
        error stop 'GP band missed the force threshold'
    if (path%convergence_status() /= GPR_NEB_FORCE_TOLERANCE) &
        error stop 'result force status'
    if (report%gp_used /= 1) error stop 'GP band without a GP'
    if (report%hyperparameter_refits <= 0) error stop 'GP never fitted'
    if (report%callback_calls /= oracle_calls) error stop 'GP call count'
    if (gpr_mpi_world_size() == 1 .and. oracle_calls /= calls) &
        error stop 'band call count'
    if (nonfinite_calls /= 0) error stop 'the oracle saw a broken geometry'
    if (calls < measured_calls) error stop 'oracle calls below the measured count'
    if (calls > measured_calls + call_slack) error stop 'oracle call budget'
    if (calls >= plain_band_calls) error stop 'GP band no cheaper'

    ! Both saddles meet conv_tol. A displacement of one reactant-product
    ! hop at that force changes the energy by at most conv_tol * hop, so
    ! the barriers and the saddle energies must agree inside that window.
    energy_tol = gp_config%conv_tol * hop
    call path%energies(energies, stat, message)
    if (stat /= GPR_SUCCESS) error stop 'GP energies'
    e_saddle = energies(report%max_energy_image + 1)
    identity_tol = real(barrier_difference_ulps, c_double) * epsilon(1.0d0) &
        * max(abs(report%barrier), 1.0d0)
    if (abs((e_saddle - energies(1)) - report%barrier) > identity_tol) &
        error stop 'barrier does not match the image energies'
    if (abs(report%barrier - plain_barrier) > energy_tol) error stop 'GP barrier'
    if (abs(e_saddle - plain_saddle_energy) > energy_tol) &
        error stop 'saddle energy'
    if (abs(energies(1) - plain_energies(1)) > energy_tol) &
        error stop 'reactant energy'
    if (abs(energies(size(energies)) - plain_energies(size(plain_energies))) &
        > energy_tol) error stop 'product energy'

    call path%image_positions(path%max_energy_image(), x, 3 * n_atoms, stat)
    if (stat /= GPR_SUCCESS) error stop 'GP saddle positions'
    if (any(x(1:3 * n_frozen) /= layer)) error stop 'layer moved'
    adatom = x(3 * n_frozen + 1:)
    call moving_atom_force(adatom, force)
    if (force > gp_config%conv_tol) error stop 'force above threshold'
    ! The bridge is the plain band's saddle, not either hollow. Comparing
    ! distances needs no absolute length.
    if (norm2(adatom - saddle) >= norm2(adatom - hollow_a) .or. &
        norm2(adatom - saddle) >= norm2(adatom - hollow_b)) &
        error stop 'GP saddle off the bridge'
    call path%release()
  end subroutine

  ! OMP_NUM_THREADS when it holds a positive count, else 1.
  function omp_threads() result(threads)
    integer :: threads, length, status
    character(len=16) :: value
    threads = 1
    call get_environment_variable('OMP_NUM_THREADS', value, length, status)
    if (status /= 0 .or. length == 0) return
    read(value, *, iostat=status) threads
    if (status /= 0 .or. threads < 1) threads = 1
  end function

  function int_string(n) result(text)
    integer, intent(in) :: n
    character(len=:), allocatable :: text
    character(len=16) :: buffer
    write(buffer, '(i0)') n
    text = trim(buffer)
  end function

end program gp_neb_test
