! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers

module prior_algebra_callbacks
  use, intrinsic :: iso_c_binding
  implicit none
contains

  subroutine identity_warp(x, y, dy, user_data) bind(C)
    real(c_double), value :: x
    real(c_double), intent(out) :: y, dy
    type(c_ptr), value :: user_data
    y = x
    dy = 1.0d0
  end subroutine

  subroutine identity_feature(x, n_in, phi, n_feat, jacobian, user_data) &
      bind(C)
    integer(c_int), value :: n_in, n_feat
    real(c_double), intent(in) :: x(n_in)
    real(c_double), intent(out) :: phi(n_feat), jacobian(n_feat * n_in)
    type(c_ptr), value :: user_data
    integer :: i
    phi = x
    jacobian = 0.0d0
    do i = 1, n_in
      jacobian((i - 1) * n_in + i) = 1.0d0
    end do
  end subroutine

  ! E = |x|^2 / 2, the harmonic potential of the C fixture.
  subroutine harmonic_force(n_atoms, positions, atomic_nrs, forces, energy, &
      energy_noise_rms, box, user_data) bind(C)
    integer(c_long), value :: n_atoms
    real(c_double), intent(in) :: positions(3 * n_atoms)
    integer(c_int), intent(in) :: atomic_nrs(n_atoms)
    real(c_double), intent(out) :: forces(3 * n_atoms)
    real(c_double), intent(out) :: energy
    type(c_ptr), value :: energy_noise_rms, box, user_data
    energy = 0.5d0 * sum(positions**2)
    forces = -positions
  end subroutine

end module prior_algebra_callbacks

program prior_algebra_test
  use, intrinsic :: iso_c_binding
  use gpr_optim
  use prior_algebra_callbacks
  implicit none

  real(c_double), parameter :: tol = 1.0d-12
  ! SCG stops at 1e-4 in the objective and parameter displacement. Keep
  ! post-SCG predictions five orders tighter while allowing BLAS-dependent
  ! variation in the final accepted iterate.
  real(c_double), parameter :: scg_tol = 1.0d-9
  real(c_double), parameter :: left(2) = [0.3d0, -0.2d0]
  real(c_double), parameter :: right(2) = [-0.1d0, 0.4d0]
  real(c_double), parameter :: lengths(2) = [0.8d0, 1.1d0]
  real(c_double), parameter :: fixture_R(12) = [0.0d0, 0.0d0, 0.0d0, &
      1.10d0, 0.0d0, 0.0d0, 0.0d0, 0.0d0, 0.0d0, 1.25d0, 0.0d0, 0.0d0]
  real(c_double), parameter :: fixture_E(2) = [-0.8d0, -0.95d0]
  real(c_double), parameter :: fixture_G(12) = [-1.2d0, 0.0d0, 0.0d0, &
      1.2d0, 0.0d0, 0.0d0, 0.4d0, 0.0d0, 0.0d0, -0.4d0, 0.0d0, 0.0d0]
  real(c_double), parameter :: query(6) = [0.0d0, 0.0d0, 0.0d0, 1.18d0, &
      0.0d0, 0.0d0]

  type(KernelHandle) :: se, matern, constant, total, scaled, swapped, &
      periodic, bad, warped, pulled, active, inverse, species, se6, lin6, &
      se3
  type(PriorHandle) :: mean, koh_prior, surface, with_se, with_kernel, &
      lj_prior, harmonic_prior
  type(PotentialHandle) :: harmonic
  type(AtomsConfig) :: mixed
  type(KOHModel) :: koh
  type(ExpertCommittee) :: committee
  type(AtomsConfig) :: atoms
  type(GPModel) :: model
  real(c_double) :: cov(1), cov_sum(1), cov_scaled(1), cov_swap(1), &
      cov_mirror(1), k_lr, k_ll, k_rr, rho
  real(c_double) :: energy, gradient(6), e_c, ev_c, g_c(6), gv_c(6)
  real(c_double) :: merged_mean, merged_var, weights(2)
  real(c_double) :: x_high(10), e_high(5), g_high(10), e_mean(5), e_var(5), &
      g_mean(10)
  real(c_double) :: x_low1(5), e_low1(5), x_high1(3), e_high1(3), &
      e_mean1(3), e_var1(3)
  real(c_double), parameter :: x6(6) = [0.1d0, 0.2d0, -0.1d0, 1.2d0, &
      0.1d0, 0.0d0]
  real(c_double), parameter :: y6(6) = [0.3d0, -0.2d0, 0.4d0, 1.0d0, &
      -0.1d0, 0.2d0]
  real(c_double), parameter :: lengths3(3) = [0.8d0, 1.1d0, 0.9d0]
  real(c_double) :: cov_ref(1)
  integer(c_long) :: evaluations
  integer :: ierr, stat, i

  se = gpr_kernel_squared_exponential(lengths, 1.3d0)
  matern = gpr_kernel_matern52(lengths, 0.7d0)
  constant = gpr_kernel_constant(0.5d0, 2)
  if (.not. (se%is_valid() .and. matern%is_valid() .and. &
      constant%is_valid())) error stop 'kernel constructor lost its handle'

  k_lr = 1.3d0 * exp(-0.5d0 * (((left(1) - right(1)) / lengths(1))**2 + &
      ((left(2) - right(2)) / lengths(2))**2))
  call se%covariance(left, 1, right, 1, 2, -1, -1, cov, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'kernel covariance failed'
  if (abs(cov(1) - k_lr) > tol) error stop 'SE covariance is not the formula'

  total = gpr_kernel_sum(se, constant)
  call total%covariance(left, 1, right, 1, 2, -1, -1, cov_sum, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'sum covariance failed'
  if (abs(cov_sum(1) - (k_lr + 0.5d0)) > tol) error stop 'sum is not k + c'

  scaled = gpr_kernel_scale(2.0d0, se)
  call scaled%covariance(left, 1, right, 1, 2, -1, -1, cov_scaled, ierr)
  if (abs(cov_scaled(1) - 2.0d0 * k_lr) > tol) error stop 'scale is not 2 k'

  swapped = gpr_kernel_invariant_swap(se, 0, 1, 2)
  call swapped%covariance(left, 1, right, 1, 2, -1, -1, cov_swap, ierr)
  call swapped%covariance([left(2), left(1)], 1, right, 1, 2, -1, -1, &
      cov_mirror, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'invariant covariance failed'
  if (abs(cov_swap(1) - cov_mirror(1)) > tol) &
      error stop 'invariant kernel changes under the swap'

  periodic = gpr_kernel_periodize(se, [0.0d0, 0.0d0, 0.5d0, 0.0d0], 2, 2)
  if (.not. periodic%is_valid()) error stop 'periodize lost its handle'
  bad = gpr_kernel_periodize(se, [0.0d0, 0.0d0, 0.5d0], 2, 2, stat=stat)
  if (stat /= GPR_ERR_INVALID_ARG .or. bad%is_valid()) &
      error stop 'periodize accepted a short shift buffer'

  call se%covariance(left, 1, right, 1, 2, -1, -1, cov(1:0), ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'short covariance buffer status'

  ! Kennedy-O'Hagan covariance structure of the multi-fidelity prior.
  koh_prior = gpr_prior_multifidelity(0.6d0, se, matern)
  call koh_prior%multifidelity_covariance(0, 1, left, 1, right, 1, 2, -1, &
      -1, cov, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'multifidelity covariance failed'
  if (abs(cov(1) - 0.6d0 * k_lr) > tol) error stop 'cov(low, high) /= rho k'
  call se%covariance(left, 1, left, 1, 2, -1, -1, cov, ierr)
  k_ll = cov(1)
  if (abs(k_ll - 1.3d0) > tol) error stop 'SE variance is not 1.3'
  call matern%covariance(right, 1, right, 1, 2, -1, -1, cov, ierr)
  k_rr = 0.36d0 * 1.3d0 + cov(1)
  call koh_prior%multifidelity_covariance(1, 1, right, 1, right, 1, 2, -1, &
      -1, cov, ierr)
  if (abs(cov(1) - k_rr) > tol) error stop 'cov(high, high) /= rho^2 k + d'

  ! The shared constant-mean fixture of the C, Python, R, Rust and Julia
  ! tests.
  atoms = AtomsConfig(2)
  mean = gpr_prior_mean_constant(-4.25d0)
  call make_model(model, atoms, mean)
  call model%predict(query, energy, gradient, 6, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'fixture predict failed'
  if (abs(energy - (-0.87040865435168646d0)) > scg_tol) &
      error stop 'constant-mean fixture energy'
  if (abs(gradient(1) - 1.4084846859597875d0) > scg_tol) &
      error stop 'constant-mean fixture gradient'

  call model%set_prior(koh_prior, ierr)
  if (ierr /= GPR_ERR_UNSUPPORTED) error stop 'multifidelity set_prior status'
  call model%set_prior_merge('bcm', ierr)
  if (ierr /= GPR_ERR_UNSUPPORTED) error stop 'bcm prior merge status'
  call model%set_prior_merge('multifidelity-lj', ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'unknown prior merge status'
  call model%set_prior_merge('off', ierr)
  if (ierr /= GPR_SUCCESS) error stop 'off prior merge status'

  ! One product-of-experts member reproduces its own posterior.
  call make_model(model, atoms, mean)
  committee = gpr_committee_create(GPR_EXPERT_POE)
  call committee%add_model(model, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'committee add_model failed'
  call model%release()
  call committee%predict(query, 6, e_c, ev_c, g_c, gv_c, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'committee predict failed'
  if (abs(e_c - (-0.87040865435168646d0)) > scg_tol) &
      error stop 'single-expert committee energy'
  if (ev_c <= 0.0d0) error stop 'committee variance is not positive'

  call gpr_prior_merge_experts(GPR_EXPERT_POE, [1.0d0, 3.0d0], &
      [1.0d0, 1.0d0], 0.0d0, 1.0d0, merged_mean, merged_var, ierr=ierr)
  if (ierr /= GPR_SUCCESS) error stop 'merge_experts failed'
  if (abs(merged_mean - 2.0d0) > tol .or. abs(merged_var - 0.5d0) > tol) &
      error stop 'product of experts is not (2, 1/2)'

  call gpr_prior_learn_expert_weights([0.0d0, 1.0d0], &
      [0.0d0, 5.0d0, 1.0d0, -4.0d0], [0.1d0, 0.1d0, 0.1d0, 0.1d0], 2, 2, &
      weights, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'learn_expert_weights failed'
  if (abs(sum(weights) - 1.0d0) > 1.0d-12) error stop 'weights off simplex'
  if (weights(1) <= weights(2)) error stop 'the accurate expert lost weight'

  ! High fidelity 1.5 s(x) + 0.2 x_1 over s(x) = 0.4 x_1 - 0.3 x_2 + 0.1.
  surface = gpr_prior_mean_linear([0.4d0, -0.3d0], 0.1d0)
  x_high = [-0.8d0, -0.6d0, -0.2d0, 0.3d0, 0.1d0, -0.5d0, 0.5d0, 0.2d0, &
      0.7d0, -0.4d0]
  do i = 1, 5
    e_high(i) = 1.5d0 * (0.4d0 * x_high(2 * i - 1) - 0.3d0 * x_high(2 * i) &
        + 0.1d0) + 0.2d0 * x_high(2 * i - 1)
    g_high(2 * i - 1) = 1.5d0 * 0.4d0 + 0.2d0
    g_high(2 * i) = -1.5d0 * 0.3d0
  end do
  koh = gpr_koh_create(GPR_KOH_KERNEL_SE, GPR_KOH_KERNEL_SE, .false., &
      .true., .false., 1.0d0, 1.0d-8, 1.0d-8)
  call koh%fit_surface(surface, x_high, e_high, 5, 2, .true., ierr, &
      G_high=g_high)
  if (ierr /= GPR_SUCCESS) error stop 'koh fit_surface failed'
  call koh%predict(x_high, 5, 2, e_mean, e_var, ierr, G_mean=g_mean)
  if (ierr /= GPR_SUCCESS) error stop 'koh predict failed'
  if (maxval(abs(e_mean - e_high)) > 1.0d-3) error stop 'koh energy fit'
  if (maxval(abs(g_mean - g_high)) > 1.0d-3) error stop 'koh gradient fit'
  call koh%get_rho(rho, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'koh get_rho failed'
  call koh%fit_surface(koh_prior, x_high, e_high, 5, 2, .false., ierr)
  if (ierr /= GPR_ERR_INVALID_ARG) error stop 'surface-less prior status'

  ! Scalar two-level fit through gpr_koh_fit_checked.
  do i = 1, 5
    x_low1(i) = 0.45d0 * (i - 1)
    e_low1(i) = 0.4d0 * sin(x_low1(i)) - 0.1d0 * x_low1(i)**2
  end do
  x_high1 = [0.0d0, 0.9d0, 1.8d0]
  e_high1 = 0.7d0 * sin(x_high1) + 0.05d0 * x_high1**2
  koh = gpr_koh_create(GPR_KOH_KERNEL_SE, GPR_KOH_KERNEL_SE, .false., &
      .true., .false., 1.0d0, 1.0d-8, 1.0d-8)
  call koh%fit(x_low1, e_low1, 5, x_high1, e_high1, 3, 1, .true., ierr)
  if (ierr /= GPR_SUCCESS) error stop 'koh fit failed'
  call koh%predict(x_high1, 3, 1, e_mean1, e_var1, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'koh scalar predict failed'
  if (maxval(abs(e_mean1 - e_high1)) > 1.0d-3) error stop 'koh scalar fit'

  ! Identity warp and identity feature map reproduce the base kernel.
  warped = gpr_kernel_warp(se, identity_warp)
  call warped%covariance(left, 1, right, 1, 2, -1, -1, cov, ierr)
  if (ierr /= GPR_SUCCESS .or. abs(cov(1) - k_lr) > tol) &
      error stop 'identity warp changed the kernel'
  pulled = gpr_kernel_change_of_variables(se, 2, 2, identity_feature)
  call pulled%covariance(left, 1, right, 1, 2, -1, -1, cov, ierr)
  if (ierr /= GPR_SUCCESS .or. abs(cov(1) - k_lr) > tol) &
      error stop 'identity pullback changed the kernel'

  active = gpr_kernel_active_dims(gpr_kernel_squared_exponential([0.8d0], &
      1.3d0), [0], 2)
  call active%covariance(left, 1, right, 1, 2, -1, -1, cov, ierr)
  if (ierr /= GPR_SUCCESS .or. abs(cov(1) - 1.3d0 * exp(-0.5d0 * &
      ((left(1) - right(1)) / 0.8d0)**2)) > tol) &
      error stop 'active_dims is not the kernel of x_1'

  ! Inverse distances are translation invariant.
  inverse = gpr_kernel_inverse_distance(gpr_kernel_squared_exponential( &
      [0.5d0], 1.0d0), atoms)
  call inverse%covariance(x6, 1, y6, 1, 6, -1, -1, cov_ref, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'inverse distance covariance failed'
  call inverse%covariance(x6 + 0.37d0, 1, y6, 1, 6, -1, -1, cov, ierr)
  if (abs(cov(1) - cov_ref(1)) > tol) &
      error stop 'inverse distance kernel is not translation invariant'

  mixed = AtomsConfig(2, atomic_nrs=[18, 10], atom_types=[0, 1], &
      positions=query)
  se3 = gpr_kernel_squared_exponential(lengths3, 1.3d0)
  species = gpr_kernel_species_active_dims(se3, mixed, 10)
  call species%covariance(x6, 1, y6, 1, 6, -1, -1, cov, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'species covariance failed'
  call se3%covariance(x6(4:6), 1, y6(4:6), 1, 3, -1, -1, cov_ref, ierr)
  if (abs(cov(1) - cov_ref(1)) > tol) &
      error stop 'species kernel is not the kernel of the neon block'

  ! with_kernel sums the kernels into the trained covariance; the values
  ! are the C fixture pins.
  se6 = gpr_kernel_squared_exponential([0.8d0, 1.1d0, 0.8d0, 1.1d0, &
      0.8d0, 1.1d0], 1.3d0)
  lin6 = gpr_kernel_linear([0.3d0, 0.3d0, 0.3d0, 0.3d0, 0.3d0, 0.3d0])
  with_se = gpr_prior_with_kernel(mean, se6)
  with_kernel = gpr_prior_with_kernel(with_se, lin6)
  call make_model(model, atoms, with_kernel)
  call model%predict(query, energy, gradient, 6, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'with_kernel predict failed'
  if (abs(energy - (-0.85619093413502512d0)) > scg_tol) &
      error stop 'with_kernel fixture energy'
  if (abs(gradient(1) - 1.6728549007147691d0) > scg_tol .or. &
      abs(gradient(4) - (-1.6786576542746396d0)) > scg_tol) &
      error stop 'with_kernel fixture gradient'

  ! Rgpot and potential means; each prior mean evaluation is counted.
  evaluations = gpr_prior_evaluations()
  lj_prior = gpr_prior_mean_rgpot('lj', 1.0d0)
  call make_model(model, atoms, lj_prior)
  call model%predict(query, energy, gradient, 6, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'rgpot predict failed'
  if (abs(energy - (-0.82280506332880321d0)) > scg_tol .or. &
      abs(gradient(1) - 2.2249136732771033d0) > scg_tol) &
      error stop 'rgpot fixture prediction'
  if (gpr_prior_evaluations() <= evaluations) &
      error stop 'rgpot prior evaluations were not counted'
  harmonic = gpr_potential_from_force(harmonic_force)
  harmonic_prior = gpr_prior_mean_potential(harmonic, atoms, 1.0d0)
  call make_model(model, atoms, harmonic_prior)
  call model%predict(query, energy, gradient, 6, ierr)
  if (ierr /= GPR_SUCCESS) error stop 'potential predict failed'
  if (abs(energy - (-0.86075693516939045d0)) > scg_tol .or. &
      abs(gradient(1) - 3.4208118768151627d0) > scg_tol .or. &
      abs(gradient(4) - (-2.2408118768151626d0)) > scg_tol) &
      error stop 'potential fixture prediction'

  print '(a)', 'Fortran prior algebra: OK'

contains

  subroutine make_model(model, atoms, prior)
    type(GPModel), intent(inout) :: model
    type(AtomsConfig), intent(in) :: atoms
    type(PriorHandle), intent(in) :: prior
    type(ModelConfig) :: config
    integer :: ierr

    config = gpr_model_config_defaults()
    config%sigma2 = 1.0d-8
    model = GPModel(GPR_MODEL_GP)
    call model%init(config, atoms, ierr)
    if (ierr /= GPR_SUCCESS) error stop 'model init failed'
    call model%set_prior(prior, ierr)
    if (ierr /= GPR_SUCCESS) error stop 'set_prior failed'
    call model%train(fixture_R, fixture_E, fixture_G, 2, 6, ierr)
    if (ierr /= GPR_SUCCESS) error stop 'fixture train failed'
  end subroutine

end program prior_algebra_test
