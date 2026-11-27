! SPDX-License-Identifier: MIT
! Copyright (c) gpridge developers
!
! Every bind(C) type of the module has the size of its C struct and the
! offset of its last member, as the C compiler lays them out
! (layout_sizes.c); the default component initializers of every
! configuration type equal the library's *_config_defaults() field by
! field, so a changed C default fails here instead of drifting; and the
! constructors return the documented values.

module layout_test_support
  use, intrinsic :: iso_c_binding
  implicit none

  interface
    integer(c_size_t) function gpr_layout_sizeof(which) &
        bind(C, name='gpr_layout_sizeof')
      import :: c_int, c_size_t
      integer(c_int), value :: which
    end function

    integer(c_size_t) function gpr_layout_last_offset(which) &
        bind(C, name='gpr_layout_last_offset')
      import :: c_int, c_size_t
      integer(c_int), value :: which
    end function
  end interface

  integer :: mismatches = 0
  integer :: drifted = 0

contains

  !> Offset of the member at address member within the struct at base.
  integer(c_size_t) function offset_of(base, member)
    type(c_ptr), intent(in) :: base, member
    offset_of = int(transfer(member, 0_c_intptr_t) - &
        transfer(base, 0_c_intptr_t), c_size_t)
  end function

  subroutine compare(name, which, fortran_size, fortran_offset)
    character(len=*), intent(in) :: name
    integer(c_int), intent(in) :: which
    integer(c_size_t), intent(in) :: fortran_size, fortran_offset

    print '(a, 4(a, i0))', name, ': sizeof C ', gpr_layout_sizeof(which), &
        ' Fortran ', fortran_size, ', last member C ', &
        gpr_layout_last_offset(which), ' Fortran ', fortran_offset
    if (gpr_layout_sizeof(which) /= fortran_size .or. &
        gpr_layout_last_offset(which) /= fortran_offset) then
      print '(a, a)', 'layout mismatch: ', name
      mismatches = mismatches + 1
    end if
  end subroutine

  subroutine drift(field)
    character(len=*), intent(in) :: field
    print '(2a)', 'default differs from the library: ', field
    drifted = drifted + 1
  end subroutine

end module layout_test_support

program layout_test
  use, intrinsic :: iso_c_binding
  use gpr_optim
  use layout_test_support
  implicit none

  type(AtomsDescriptor), target :: atoms
  type(ModelConfig), target :: model
  type(DimerConfig), target :: dimer
  type(DimerConfig) :: library_dimer
  type(ModelConfig) :: library_model
  type(NEBConfig) :: library_neb
  type(MinimizeConfig) :: library_minimize
  type(OCINEBConfig) :: library_oci
  type(NEBConfig), target :: neb
  type(MinimizeConfig), target :: minimize
  type(DimerReport), target :: dimer_report
  type(NEBReport), target :: neb_report
  type(OCINEBConfig), target :: oci
  type(LocalBandConfig), target :: local
  type(LocalBandConfig) :: library_local
  type(PeriodicBandConfig), target :: periodic
  type(PeriodicBandConfig) :: library_periodic
  type(RFFSelection), target :: rff_sel
  type(LJParams), target :: lj_params
  type(MarginalLikelihoodReport), target :: marginal_report
  type(CalibrationReport), target :: calibration_report
  type(NoiseFloorReport), target :: noise_floor
  type(BQFitReport), target :: bq_fit_report
  type(DerivativeOptions), target :: derivative_options
  type(DerivativeOptions) :: library_derivative
  type(DerivativeReport), target :: derivative_report
  type(HTSTOptions), target :: htst_options
  type(HTSTOptions) :: library_htst
  type(HTSTHalf), target :: htst_half
  type(FESConfig), target :: fes_config
  type(FESRateConfig), target :: fes_rate_config
  type(FESRateReport), target :: fes_rate_report
  type(ModelConfigV15), target :: model_v15

  call compare('gpr_atoms_config_t', 0_c_int, c_sizeof(atoms), &
      offset_of(c_loc(atoms), c_loc(atoms%actdist_fro)))
  call compare('gpr_model_config_t', 1_c_int, c_sizeof(model), &
      offset_of(c_loc(model), c_loc(model%use_hssvd_backend)))
  call compare('gpr_dimer_config_t', 2_c_int, c_sizeof(dimer), &
      offset_of(c_loc(dimer), c_loc(dimer%vibrational_stencil)))
  call compare('gpr_neb_config_t', 3_c_int, c_sizeof(neb), &
      offset_of(c_loc(neb), c_loc(neb%use_ff_prior_mean)))
  call compare('gpr_minimize_config_t', 4_c_int, c_sizeof(minimize), &
      offset_of(c_loc(minimize), c_loc(minimize%seed)))
  call compare('gpr_dimer_report_t', 5_c_int, c_sizeof(dimer_report), &
      offset_of(c_loc(dimer_report), c_loc(dimer_report%certified)))
  call compare('gpr_neb_report_t', 6_c_int, c_sizeof(neb_report), &
      offset_of(c_loc(neb_report), c_loc(neb_report%n_certificate_calls)))
  call compare('gpr_ocineb_config_t', 7_c_int, c_sizeof(oci), &
      offset_of(c_loc(oci), c_loc(oci%max_burst_displacement)))
  call compare('gpr_local_band_config_t', 8_c_int, c_sizeof(local), &
      offset_of(c_loc(local), c_loc(local%vibrational_stencil)))
  call compare('gpr_periodic_band_config_t', 9_c_int, c_sizeof(periodic), &
      offset_of(c_loc(periodic), c_loc(periodic%convergence_norm)))
  call compare('gpr_rff_selection_t', 10_c_int, c_sizeof(rff_sel), &
      offset_of(c_loc(rff_sel), c_loc(rff_sel%full_gram_bytes)))
  call compare('gpr_lj_params_t', 11_c_int, c_sizeof(lj_params), &
      offset_of(c_loc(lj_params), c_loc(lj_params%sigma)))
  call compare('gpr_marginal_likelihood_report_t', 12_c_int, &
      c_sizeof(marginal_report), offset_of(c_loc(marginal_report), &
      c_loc(marginal_report%optimizer_iterations)))
  call compare('gpr_calibration_report_t', 13_c_int, &
      c_sizeof(calibration_report), offset_of(c_loc(calibration_report), &
      c_loc(calibration_report%mean_log_predictive_density)))
  call compare('gpr_noise_floor_report_t', 14_c_int, c_sizeof(noise_floor), &
      offset_of(c_loc(noise_floor), c_loc(noise_floor%certified)))
  call compare('gpr_bq_fit_report_t', 15_c_int, c_sizeof(bq_fit_report), &
      offset_of(c_loc(bq_fit_report), c_loc(bq_fit_report%failed_trials)))
  call compare('gpr_derivative_options_t', 16_c_int, &
      c_sizeof(derivative_options), offset_of(c_loc(derivative_options), &
      c_loc(derivative_options%variance_step)))
  call compare('gpr_derivative_report_t', 17_c_int, &
      c_sizeof(derivative_report), offset_of(c_loc(derivative_report), &
      c_loc(derivative_report%factor_appended)))
  call compare('gpr_htst_options_t', 18_c_int, c_sizeof(htst_options), &
      offset_of(c_loc(htst_options), c_loc(htst_options%variance_step)))
  call compare('gpr_htst_half_t', 19_c_int, c_sizeof(htst_half), &
      offset_of(c_loc(htst_half), c_loc(htst_half%omega_scale)))
  call compare('gpr_fes_config_t', 20_c_int, c_sizeof(fes_config), &
      offset_of(c_loc(fes_config), c_loc(fes_config%ard)))
  call compare('gpr_fes_rate_config_t', 21_c_int, c_sizeof(fes_rate_config), &
      offset_of(c_loc(fes_rate_config), &
      c_loc(fes_rate_config%saddle_tolerance)))
  call compare('gpr_fes_rate_report_t', 22_c_int, c_sizeof(fes_rate_report), &
      offset_of(c_loc(fes_rate_report), &
      c_loc(fes_rate_report%saddle_gradient_norm)))
  call compare('gpr_model_config_v15_t', 23_c_int, c_sizeof(model_v15), &
      offset_of(c_loc(model_v15), c_loc(model_v15%hyperparameter_optimizer)))
  if (mismatches /= 0) error stop 'bind(C) layouts differ from the C structs'

  ! The variables above still hold their default initialization.
  ! ModelConfig: the initializers against gpr_model_config_defaults().
  library_model = gpr_model_config_defaults()
  if (model%sigma2 /= library_model%sigma2) &
      call drift('ModelConfig%sigma2')
  if (model%jitter_sigma2 /= library_model%jitter_sigma2) &
      call drift('ModelConfig%jitter_sigma2')
  if (model%magn_sigma2 /= library_model%magn_sigma2) &
      call drift('ModelConfig%magn_sigma2')
  if (model%const_sigma2 /= library_model%const_sigma2) &
      call drift('ModelConfig%const_sigma2')
  if (model%prior_mu /= library_model%prior_mu) &
      call drift('ModelConfig%prior_mu')
  if (model%prior_nu /= library_model%prior_nu) &
      call drift('ModelConfig%prior_nu')
  if (model%prior_s2 /= library_model%prior_s2) &
      call drift('ModelConfig%prior_s2')
  if (model%optim_alg /= library_model%optim_alg) &
      call drift('ModelConfig%optim_alg')
  if (model%max_iter /= library_model%max_iter) &
      call drift('ModelConfig%max_iter')
  if (model%tol_func /= library_model%tol_func) &
      call drift('ModelConfig%tol_func')
  if (model%tol_sol /= library_model%tol_sol) &
      call drift('ModelConfig%tol_sol')
  if (model%report_level /= library_model%report_level) &
      call drift('ModelConfig%report_level')
  if (model%tp_hyperprior_a /= library_model%tp_hyperprior_a) &
      call drift('ModelConfig%tp_hyperprior_a')
  if (model%tp_hyperprior_b /= library_model%tp_hyperprior_b) &
      call drift('ModelConfig%tp_hyperprior_b')
  if (model%use_zbl_prior_mean /= library_model%use_zbl_prior_mean) &
      call drift('ModelConfig%use_zbl_prior_mean')
  if (model%use_ff_prior_mean /= library_model%use_ff_prior_mean) &
      call drift('ModelConfig%use_ff_prior_mean')
  if (model%use_hssvd_backend /= library_model%use_hssvd_backend) &
      call drift('ModelConfig%use_hssvd_backend')

  ! NEBConfig: the initializers against gpr_neb_config_defaults().
  library_neb = gpr_neb_config_defaults()
  if (neb%mode /= library_neb%mode) &
      call drift('NEBConfig%mode')
  if (neb%conv_tol /= library_neb%conv_tol) &
      call drift('NEBConfig%conv_tol')
  if (neb%max_outer_iter /= library_neb%max_outer_iter) &
      call drift('NEBConfig%max_outer_iter')
  if (neb%max_inner_iter /= library_neb%max_inner_iter) &
      call drift('NEBConfig%max_inner_iter')
  if (neb%inner_step_size /= library_neb%inner_step_size) &
      call drift('NEBConfig%inner_step_size')
  if (neb%spring_constant /= library_neb%spring_constant) &
      call drift('NEBConfig%spring_constant')
  if (neb%climbing_image /= library_neb%climbing_image) &
      call drift('NEBConfig%climbing_image')
  if (neb%ci_activation_tol /= library_neb%ci_activation_tol) &
      call drift('NEBConfig%ci_activation_tol')
  if (neb%n_atoms /= library_neb%n_atoms) &
      call drift('NEBConfig%n_atoms')
  if (neb%use_idpp /= library_neb%use_idpp) &
      call drift('NEBConfig%use_idpp')
  if (neb%acquisition /= library_neb%acquisition) &
      call drift('NEBConfig%acquisition')
  if (neb%ucb_kappa /= library_neb%ucb_kappa) &
      call drift('NEBConfig%ucb_kappa')
  if (neb%evals_per_iter /= library_neb%evals_per_iter) &
      call drift('NEBConfig%evals_per_iter')
  if (neb%use_triplet /= library_neb%use_triplet) &
      call drift('NEBConfig%use_triplet')
  if (neb%seed /= library_neb%seed) &
      call drift('NEBConfig%seed')
  if (neb%verbose /= library_neb%verbose) &
      call drift('NEBConfig%verbose')
  if (neb%uncertainty_mode /= library_neb%uncertainty_mode) &
      call drift('NEBConfig%uncertainty_mode')
  if (neb%use_psis_laplace /= library_neb%use_psis_laplace) &
      call drift('NEBConfig%use_psis_laplace')
  if (neb%use_psis_deterministic /= library_neb%use_psis_deterministic) &
      call drift('NEBConfig%use_psis_deterministic')
  if (neb%use_delta_method /= library_neb%use_delta_method) &
      call drift('NEBConfig%use_delta_method')
  if (neb%use_zbl_prior_mean /= library_neb%use_zbl_prior_mean) &
      call drift('NEBConfig%use_zbl_prior_mean')
  if (neb%rff_features /= library_neb%rff_features) &
      call drift('NEBConfig%rff_features')
  if (neb%hyperparameter_mode /= library_neb%hyperparameter_mode) &
      call drift('NEBConfig%hyperparameter_mode')
  if (neb%hyperparameter_objective /= library_neb%hyperparameter_objective) &
      call drift('NEBConfig%hyperparameter_objective')
  if (neb%max_inner_iter_gp /= library_neb%max_inner_iter_gp) &
      call drift('NEBConfig%max_inner_iter_gp')
  if (neb%inner_conv_tol /= library_neb%inner_conv_tol) &
      call drift('NEBConfig%inner_conv_tol')
  if (neb%trust_metric /= library_neb%trust_metric) &
      call drift('NEBConfig%trust_metric')
  if (neb%use_adaptive_trust /= library_neb%use_adaptive_trust) &
      call drift('NEBConfig%use_adaptive_trust')
  if (neb%trust_radius /= library_neb%trust_radius) &
      call drift('NEBConfig%trust_radius')
  if (neb%trust_adaptive_A /= library_neb%trust_adaptive_A) &
      call drift('NEBConfig%trust_adaptive_A')
  if (neb%trust_adaptive_floor /= library_neb%trust_adaptive_floor) &
      call drift('NEBConfig%trust_adaptive_floor')
  if (neb%trust_t_min /= library_neb%trust_t_min) &
      call drift('NEBConfig%trust_t_min')
  if (neb%trust_delta_explore /= library_neb%trust_delta_explore) &
      call drift('NEBConfig%trust_delta_explore')
  if (neb%trust_half_life /= library_neb%trust_half_life) &
      call drift('NEBConfig%trust_half_life')
  if (neb%trust_ratio_at_limit /= library_neb%trust_ratio_at_limit) &
      call drift('NEBConfig%trust_ratio_at_limit')
  if (neb%scalapack_block_size /= library_neb%scalapack_block_size) &
      call drift('NEBConfig%scalapack_block_size')
  if (neb%scalapack_nprow /= library_neb%scalapack_nprow) &
      call drift('NEBConfig%scalapack_nprow')
  if (neb%lbfgs_max_move /= library_neb%lbfgs_max_move) &
      call drift('NEBConfig%lbfgs_max_move')
  if (neb%lbfgs_memory /= library_neb%lbfgs_memory) &
      call drift('NEBConfig%lbfgs_memory')
  if (neb%lbfgs_inverse_curvature /= library_neb%lbfgs_inverse_curvature) &
      call drift('NEBConfig%lbfgs_inverse_curvature')
  if (neb%lbfgs_finite_difference /= library_neb%lbfgs_finite_difference) &
      call drift('NEBConfig%lbfgs_finite_difference')
  if (neb%lbfgs_auto_scale /= library_neb%lbfgs_auto_scale) &
      call drift('NEBConfig%lbfgs_auto_scale')
  if (neb%lbfgs_angle_reset /= library_neb%lbfgs_angle_reset) &
      call drift('NEBConfig%lbfgs_angle_reset')
  if (neb%lbfgs_distance_reset /= library_neb%lbfgs_distance_reset) &
      call drift('NEBConfig%lbfgs_distance_reset')
  if (neb%reparam_period /= library_neb%reparam_period) &
      call drift('NEBConfig%reparam_period')
  if (neb%reparam_tol /= library_neb%reparam_tol) &
      call drift('NEBConfig%reparam_tol')
  if (neb%use_ff_prior_mean /= library_neb%use_ff_prior_mean) &
      call drift('NEBConfig%use_ff_prior_mean')

  ! MinimizeConfig: the initializers against gpr_minimize_config_defaults().
  library_minimize = gpr_minimize_config_defaults()
  if (minimize%trust_radius /= library_minimize%trust_radius) &
      call drift('MinimizeConfig%trust_radius')
  if (minimize%conv_tol /= library_minimize%conv_tol) &
      call drift('MinimizeConfig%conv_tol')
  if (minimize%max_iter /= library_minimize%max_iter) &
      call drift('MinimizeConfig%max_iter')
  if (minimize%max_oracle_calls /= library_minimize%max_oracle_calls) &
      call drift('MinimizeConfig%max_oracle_calls')
  if (minimize%gp_train_iter /= library_minimize%gp_train_iter) &
      call drift('MinimizeConfig%gp_train_iter')
  if (minimize%n_initial_perturb /= library_minimize%n_initial_perturb) &
      call drift('MinimizeConfig%n_initial_perturb')
  if (minimize%perturb_scale /= library_minimize%perturb_scale) &
      call drift('MinimizeConfig%perturb_scale')
  if (minimize%max_move /= library_minimize%max_move) &
      call drift('MinimizeConfig%max_move')
  if (minimize%max_training_points /= library_minimize%max_training_points) &
      call drift('MinimizeConfig%max_training_points')
  if (minimize%fps_history /= library_minimize%fps_history) &
      call drift('MinimizeConfig%fps_history')
  if (minimize%jitter_sigma2 /= library_minimize%jitter_sigma2) &
      call drift('MinimizeConfig%jitter_sigma2')
  if (minimize%verbose /= library_minimize%verbose) &
      call drift('MinimizeConfig%verbose')
  if (minimize%seed /= library_minimize%seed) &
      call drift('MinimizeConfig%seed')

  ! OCINEBConfig: the initializers against gpr_ocineb_config_defaults().
  library_oci = gpr_ocineb_config_defaults()
  if (oci%use_mmf /= library_oci%use_mmf) &
      call drift('OCINEBConfig%use_mmf')
  if (oci%trigger_force /= library_oci%trigger_force) &
      call drift('OCINEBConfig%trigger_force')
  if (oci%trigger_factor /= library_oci%trigger_factor) &
      call drift('OCINEBConfig%trigger_factor')
  if (oci%max_steps /= library_oci%max_steps) &
      call drift('OCINEBConfig%max_steps')
  if (oci%alignment_cos_tol /= library_oci%alignment_cos_tol) &
      call drift('OCINEBConfig%alignment_cos_tol')
  if (oci%force_tolerance /= library_oci%force_tolerance) &
      call drift('OCINEBConfig%force_tolerance')
  if (oci%dimer_max_phases /= library_oci%dimer_max_phases) &
      call drift('OCINEBConfig%dimer_max_phases')
  if (oci%dimer_max_inner_iter /= library_oci%dimer_max_inner_iter) &
      call drift('OCINEBConfig%dimer_max_inner_iter')
  if (oci%dimer_max_rot_iter /= library_oci%dimer_max_rot_iter) &
      call drift('OCINEBConfig%dimer_max_rot_iter')
  if (oci%dimer_eval_image1 /= library_oci%dimer_eval_image1) &
      call drift('OCINEBConfig%dimer_eval_image1')
  if (oci%perturb_along_tangent /= library_oci%perturb_along_tangent) &
      call drift('OCINEBConfig%perturb_along_tangent')
  if (oci%max_burst_displacement /= library_oci%max_burst_displacement) &
      call drift('OCINEBConfig%max_burst_displacement')

  library_derivative = gpr_derivative_options_defaults()
  if (derivative_options%energy_unit /= library_derivative%energy_unit) &
      call drift('DerivativeOptions%energy_unit')
  if (derivative_options%length_unit /= library_derivative%length_unit) &
      call drift('DerivativeOptions%length_unit')
  if (derivative_options%project_rigid /= library_derivative%project_rigid) &
      call drift('DerivativeOptions%project_rigid')
  if (derivative_options%max_energy_std /= &
      library_derivative%max_energy_std) &
      call drift('DerivativeOptions%max_energy_std')
  if (derivative_options%variance_step /= library_derivative%variance_step) &
      call drift('DerivativeOptions%variance_step')

  library_htst = gpr_htst_options_defaults()
  if (htst_options%enabled /= library_htst%enabled) &
      call drift('HTSTOptions%enabled')
  if (htst_options%mode /= library_htst%mode) &
      call drift('HTSTOptions%mode')
  if (htst_options%project_translation /= library_htst%project_translation) &
      call drift('HTSTOptions%project_translation')
  if (htst_options%project_rotation /= library_htst%project_rotation) &
      call drift('HTSTOptions%project_rotation')
  if (htst_options%max_measured /= library_htst%max_measured) &
      call drift('HTSTOptions%max_measured')
  if (htst_options%omega_scale /= library_htst%omega_scale) &
      call drift('HTSTOptions%omega_scale')
  if (htst_options%tolerance /= library_htst%tolerance) &
      call drift('HTSTOptions%tolerance')
  if (htst_options%fd_step /= library_htst%fd_step) &
      call drift('HTSTOptions%fd_step')
  if (htst_options%variance_step /= library_htst%variance_step) &
      call drift('HTSTOptions%variance_step')

  library_local = gpr_local_band_config_defaults()
  if (local%fraction /= library_local%fraction) &
      call drift('LocalBandConfig%fraction')
  if (local%window /= library_local%window) &
      call drift('LocalBandConfig%window')
  if (local%pair_cutoff /= library_local%pair_cutoff) &
      call drift('LocalBandConfig%pair_cutoff')
  if (local%phase /= library_local%phase) &
      call drift('LocalBandConfig%phase')
  if (local%force_stop_certificate /= library_local%force_stop_certificate) &
      call drift('LocalBandConfig%force_stop_certificate')
  if (local%certificate_step /= library_local%certificate_step) &
      call drift('LocalBandConfig%certificate_step')

  library_periodic = gpr_periodic_band_config_defaults()
  if (periodic%fmax /= library_periodic%fmax) &
      call drift('PeriodicBandConfig%fmax')
  if (periodic%spring_constant /= library_periodic%spring_constant) &
      call drift('PeriodicBandConfig%spring_constant')
  if (periodic%max_move /= library_periodic%max_move) &
      call drift('PeriodicBandConfig%max_move')
  if (periodic%steps /= library_periodic%steps) &
      call drift('PeriodicBandConfig%steps')
  if (periodic%climb /= library_periodic%climb) &
      call drift('PeriodicBandConfig%climb')
  if (periodic%initial /= library_periodic%initial) &
      call drift('PeriodicBandConfig%initial')
  if (periodic%seed /= library_periodic%seed) &
      call drift('PeriodicBandConfig%seed')
  if (periodic%verbose /= library_periodic%verbose) &
      call drift('PeriodicBandConfig%verbose')
  if (periodic%convergence_norm /= library_periodic%convergence_norm) &
      call drift('PeriodicBandConfig%convergence_norm')

  ! DimerConfig: the initializers against gpr_dimer_config_defaults().
  library_dimer = gpr_dimer_config_defaults()
  if (dimer%dimer_sep /= library_dimer%dimer_sep) &
      call drift('DimerConfig%dimer_sep')
  if (dimer%T_dimer /= library_dimer%T_dimer) &
      call drift('DimerConfig%T_dimer')
  if (dimer%conv_norm /= library_dimer%conv_norm) &
      call drift('DimerConfig%conv_norm')
  if (dimer%T_anglerot_init /= library_dimer%T_anglerot_init) &
      call drift('DimerConfig%T_anglerot_init')
  if (dimer%num_iter_initrot /= library_dimer%num_iter_initrot) &
      call drift('DimerConfig%num_iter_initrot')
  if (dimer%T_anglerot_gp /= library_dimer%T_anglerot_gp) &
      call drift('DimerConfig%T_anglerot_gp')
  if (dimer%num_iter_rot_gp /= library_dimer%num_iter_rot_gp) &
      call drift('DimerConfig%num_iter_rot_gp')
  if (dimer%initrot_nogp /= library_dimer%initrot_nogp) &
      call drift('DimerConfig%initrot_nogp')
  if (dimer%step_length /= library_dimer%step_length) &
      call drift('DimerConfig%step_length')
  if (dimer%max_step_length /= library_dimer%max_step_length) &
      call drift('DimerConfig%max_step_length')
  if (dimer%disp_max /= library_dimer%disp_max) &
      call drift('DimerConfig%disp_max')
  if (dimer%ratio_at_limit /= library_dimer%ratio_at_limit) &
      call drift('DimerConfig%ratio_at_limit')
  if (dimer%num_bigiter /= library_dimer%num_bigiter) &
      call drift('DimerConfig%num_bigiter')
  if (dimer%num_iter /= library_dimer%num_iter) &
      call drift('DimerConfig%num_iter')
  if (dimer%num_bigiter_initloc /= library_dimer%num_bigiter_initloc) &
      call drift('DimerConfig%num_bigiter_initloc')
  if (dimer%num_bigiter_initparam /= library_dimer%num_bigiter_initparam) &
      call drift('DimerConfig%num_bigiter_initparam')
  if (dimer%islarge_num_iter /= library_dimer%islarge_num_iter) &
      call drift('DimerConfig%islarge_num_iter')
  if (dimer%eval_image1 /= library_dimer%eval_image1) &
      call drift('DimerConfig%eval_image1')
  if (dimer%divisor_T_dimer_gp /= library_dimer%divisor_T_dimer_gp) &
      call drift('DimerConfig%divisor_T_dimer_gp')
  if (dimer%use_prune /= library_dimer%use_prune) &
      call drift('DimerConfig%use_prune')
  if (dimer%start_prune_at /= library_dimer%start_prune_at) &
      call drift('DimerConfig%start_prune_at')
  if (dimer%nprune_vals /= library_dimer%nprune_vals) &
      call drift('DimerConfig%nprune_vals')
  if (dimer%prune_threshold /= library_dimer%prune_threshold) &
      call drift('DimerConfig%prune_threshold')
  if (any(dimer%cell /= library_dimer%cell)) &
      call drift('DimerConfig%cell')
  if (dimer%gp_sigma2 /= library_dimer%gp_sigma2) &
      call drift('DimerConfig%gp_sigma2')
  if (dimer%gp_jitter /= library_dimer%gp_jitter) &
      call drift('DimerConfig%gp_jitter')
  if (dimer%gp_max_iter /= library_dimer%gp_max_iter) &
      call drift('DimerConfig%gp_max_iter')
  if (dimer%uncertainty_mode /= library_dimer%uncertainty_mode) &
      call drift('DimerConfig%uncertainty_mode')
  if (dimer%variance_accept_tau /= library_dimer%variance_accept_tau) &
      call drift('DimerConfig%variance_accept_tau')
  if (dimer%variance_accept_tau_relative /= library_dimer%variance_accept_tau_relative) &
      call drift('DimerConfig%variance_accept_tau_relative')
  if (dimer%use_psis_laplace /= library_dimer%use_psis_laplace) &
      call drift('DimerConfig%use_psis_laplace')
  if (dimer%use_psis_deterministic /= library_dimer%use_psis_deterministic) &
      call drift('DimerConfig%use_psis_deterministic')
  if (dimer%use_delta_method /= library_dimer%use_delta_method) &
      call drift('DimerConfig%use_delta_method')
  if (dimer%use_zbl_prior_mean /= library_dimer%use_zbl_prior_mean) &
      call drift('DimerConfig%use_zbl_prior_mean')
  if (dimer%report_level /= library_dimer%report_level) &
      call drift('DimerConfig%report_level')
  if (dimer%es_use_adaptive_threshold /= library_dimer%es_use_adaptive_threshold) &
      call drift('DimerConfig%es_use_adaptive_threshold')
  if (dimer%es_threshold /= library_dimer%es_threshold) &
      call drift('DimerConfig%es_threshold')
  if (dimer%es_adaptive_A /= library_dimer%es_adaptive_A) &
      call drift('DimerConfig%es_adaptive_A')
  if (dimer%es_adaptive_floor /= library_dimer%es_adaptive_floor) &
      call drift('DimerConfig%es_adaptive_floor')
  if (dimer%es_t_min /= library_dimer%es_t_min) &
      call drift('DimerConfig%es_t_min')
  if (dimer%es_delta_explore /= library_dimer%es_delta_explore) &
      call drift('DimerConfig%es_delta_explore')
  if (dimer%es_half_life /= library_dimer%es_half_life) &
      call drift('DimerConfig%es_half_life')
  if (dimer%use_ff_prior_mean /= library_dimer%use_ff_prior_mean) &
      call drift('DimerConfig%use_ff_prior_mean')
  if (drifted /= 0) error stop 'Fortran defaults differ from the library'

  ! The constructors return the values gpr_optim_c.h documents.
  neb = NEBConfig()
  if (neb%mode /= GPR_NEB_GP_OIE) error stop 'NEBConfig mode'
  if (neb%conv_tol /= 0.05d0) error stop 'NEBConfig conv_tol'
  if (neb%spring_constant /= 5.0d0) error stop 'NEBConfig spring_constant'
  if (neb%acquisition /= GPR_ACQ_TPE) error stop 'NEBConfig acquisition'
  if (neb%seed /= 42) error stop 'NEBConfig seed'
  if (neb%trust_metric /= GPR_DIST_EMD) error stop 'NEBConfig trust_metric'
  if (neb%lbfgs_max_move /= 0.1d0) error stop 'NEBConfig lbfgs_max_move'
  if (neb%reparam_tol /= -1.0d0) error stop 'NEBConfig reparam_tol'
  if (neb%use_ff_prior_mean /= 0) error stop 'NEBConfig use_ff_prior_mean'
  neb = gpr_neb_config_defaults()
  if (neb%lbfgs_memory /= 20) error stop 'gpr_neb_config_defaults'

  model = ModelConfig()
  if (model%sigma2 /= 1.0d-4) error stop 'ModelConfig sigma2'
  if (model%jitter_sigma2 /= 1.0d-4) error stop 'ModelConfig jitter_sigma2'
  if (model%optim_alg /= GPR_OPT_SCG) error stop 'ModelConfig optim_alg'
  if (model%max_iter /= 400) error stop 'ModelConfig max_iter'
  if (model%tp_hyperprior_b /= 1.0d-20) error stop 'ModelConfig tp_hyperprior_b'
  if (model%use_ff_prior_mean /= 0) error stop 'ModelConfig use_ff_prior_mean'
  if (model%use_hssvd_backend /= 1) error stop 'ModelConfig use_hssvd_backend'

  minimize = MinimizeConfig()
  if (minimize%conv_tol /= 5.0d-3) error stop 'MinimizeConfig conv_tol'
  if (minimize%max_iter /= 500) error stop 'MinimizeConfig max_iter'
  if (minimize%jitter_sigma2 /= 1.0d-6) error stop 'MinimizeConfig jitter'
  if (minimize%seed /= 42) error stop 'MinimizeConfig seed'

  oci = OCINEBConfig()
  if (oci%use_mmf /= 1) error stop 'OCINEBConfig use_mmf'
  if (oci%trigger_factor /= 0.31d0) error stop 'OCINEBConfig trigger_factor'
  if (oci%alignment_cos_tol /= 0.85d0) error stop 'OCINEBConfig alignment'
  if (oci%dimer_max_rot_iter /= 10) error stop 'OCINEBConfig rotations'
  if (oci%dimer_eval_image1 /= 1) error stop 'OCINEBConfig eval_image1'
  if (oci%max_burst_displacement /= 0.0d0) &
      error stop 'OCINEBConfig max_burst_displacement'

  print '(a)', 'fortran layout test passed'
end program layout_test
