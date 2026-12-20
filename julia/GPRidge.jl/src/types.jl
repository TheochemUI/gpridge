# Layout of the C API structs in gpr/capi/gpridge_c.h on LP64.
# Field order is the header's. check_layout() compares offsets with the
# values offsetof reports for that header, so a drifted struct fails before
# any ccall.

struct AtomsConfig
    n_atoms_total::Cint
    is_frozen::Ptr{Cint}
    atom_types::Ptr{Cint}
    atomic_nrs::Ptr{Cint}
    positions::Ptr{Cdouble}
    actdist_fro::Cdouble
end

struct ModelConfig
    sigma2::Cdouble
    jitter_sigma2::Cdouble
    magn_sigma2::Cdouble
    const_sigma2::Cdouble
    prior_mu::Cdouble
    prior_nu::Cdouble
    prior_s2::Cdouble
    optim_alg::Cint
    max_iter::Cint
    tol_func::Cdouble
    tol_sol::Cdouble
    report_level::Cint
    tp_hyperprior_a::Cdouble
    tp_hyperprior_b::Cdouble
    use_zbl_prior_mean::Cint
    use_ff_prior_mean::Cint
    use_hssvd_backend::Cint
end

struct NebConfig
    mode::Cint
    conv_tol::Cdouble
    max_outer_iter::Cint
    max_inner_iter::Cint
    inner_step_size::Cdouble
    spring_constant::Cdouble
    climbing_image::Cint
    ci_activation_tol::Cdouble
    n_atoms::Cint
    use_idpp::Cint
    acquisition::Cint
    ucb_kappa::Cdouble
    evals_per_iter::Cint
    use_triplet::Cint
    seed::Cuint
    verbose::Cint
    uncertainty_mode::Cint
    use_psis_laplace::Cint
    use_psis_deterministic::Cint
    use_delta_method::Cint
    use_zbl_prior_mean::Cint
    rff_features::Cint
    hyperparameter_mode::Cint
    hyperparameter_objective::Cint
    max_inner_iter_gp::Cint
    inner_conv_tol::Cdouble
    trust_metric::Cint
    use_adaptive_trust::Cint
    trust_radius::Cdouble
    trust_adaptive_A::Cdouble
    trust_adaptive_floor::Cdouble
    trust_t_min::Cdouble
    trust_delta_explore::Cdouble
    trust_half_life::Cint
    trust_ratio_at_limit::Cdouble
    scalapack_block_size::Cint
    scalapack_nprow::Cint
    lbfgs_max_move::Cdouble
    lbfgs_memory::Cint
    lbfgs_inverse_curvature::Cdouble
    lbfgs_finite_difference::Cdouble
    lbfgs_auto_scale::Cint
    lbfgs_angle_reset::Cint
    lbfgs_distance_reset::Cint
    reparam_period::Cint
    reparam_tol::Cdouble
    use_ff_prior_mean::Cint
end

struct LocalBandConfig
    fraction::Cdouble
    radius::Cdouble
    window::Cint
    trust::Cdouble
    inner_max::Cint
    refit_iters::Cint
    inner_tol_factor::Cdouble
    phase::Cint
    refit_every::Cint
    noise::Cdouble
    pair_cutoff::Cdouble
    pair_spacing::Cdouble
    far_trust::Cdouble
    far_refresh::Cdouble
    initial_sweep::Cint
    batch::Cint
    batch_growth::Cint
    batch_max::Cint
    sweep_images::Cint
    jacobi::Cint
    grow_radius::Cdouble
    safeguard::Cint
    keep_memory::Cint
    residual::Cint
    pair_split::Cdouble
    pair_tail_refresh::Cdouble
    cycles::Cint
    sweep::Cint
    force_stop_certificate::Cint
    certificate_step::Cdouble
    vibrational_stencil::Cint
end

struct PeriodicBandConfig
    fmax::Cdouble
    spring_constant::Cdouble
    max_move::Cdouble
    steps::Cint
    climb::Cint
    initial::Cint
    seed::Cuint
    verbose::Cint
    convergence_norm::Cint
end

struct DimerConfig
    dimer_sep::Cdouble
    T_dimer::Cdouble
    conv_norm::Cint
    T_anglerot_init::Cdouble
    num_iter_initrot::Cint
    T_anglerot_gp::Cdouble
    num_iter_rot_gp::Cint
    initrot_nogp::Cint
    step_length::Cdouble
    max_step_length::Cdouble
    disp_max::Cdouble
    ratio_at_limit::Cdouble
    num_bigiter::Cint
    num_iter::Cint
    num_bigiter_initloc::Cint
    num_bigiter_initparam::Cint
    islarge_num_iter::Cint
    eval_image1::Cint
    divisor_T_dimer_gp::Cint
    use_prune::Cint
    start_prune_at::Cint
    nprune_vals::Cint
    prune_threshold::Cdouble
    cell::NTuple{9, Cdouble}
    gp_sigma2::Cdouble
    gp_jitter::Cdouble
    gp_max_iter::Cint
    uncertainty_mode::Cint
    variance_accept_tau::Cdouble
    variance_accept_tau_relative::Cdouble
    use_psis_laplace::Cint
    use_psis_deterministic::Cint
    use_delta_method::Cint
    use_zbl_prior_mean::Cint
    report_level::Cint
    es_use_adaptive_threshold::Cint
    es_threshold::Cdouble
    es_adaptive_A::Cdouble
    es_adaptive_floor::Cdouble
    es_t_min::Cdouble
    es_delta_explore::Cdouble
    es_half_life::Cint
    use_ff_prior_mean::Cint
    vibrational_stencil::Cint
end

struct DimerReport
    struct_size::Csize_t
    converged::Cint
    stop::Cint
    curvature::Cdouble
    final_force_norm::Cdouble
    n_force_calls::Clong
    n_gp_calls::Clong
    n_iterations::Clong
    max_oracle_calls::Cint
    energy_zero_level::Cdouble
    certificate_step::Cdouble
    n_certificate_calls::Clong
    certified::Cint
end

"""Training-set bound and user row selection (ABI 1.28)."""
struct TrainingConfig
    struct_size::Csize_t
    max_observations::Cint
    retain_rows::Ptr{Cvoid}
    retain_user_data::Ptr{Cvoid}
end

struct MarginalLikelihoodReport
    objective::Cdouble
    log_determinant::Cdouble
    quadratic::Cdouble
    signal_variance::Cdouble
    noise_variance::Cdouble
    n_lengthscales::Cint
    optimizer_iterations::Cint
end

struct CalibrationReport
    components::Csize_t
    nominal_probability::Cdouble
    empirical_coverage::Cdouble
    calibrated_coverage::Cdouble
    posterior_variance_scale::Cdouble
    calibration_scale::Cdouble
    mean_standardized_residual::Cdouble
    rms_standardized_residual::Cdouble
    mean_log_predictive_density::Cdouble
end

"""Scalar GP and Bayesian quadrature configuration (ABI 1.17)."""
struct BQConfig
    dimension::Cint
    kernel::Cint
    ard::Cint
    hyper_mode::Cint
    magn_sigma2::Cdouble
    lengthscale::Cdouble
    extra_sigma2::Cdouble
    optimize_extra_sigma2::Cint
    jitter_sigma2::Cdouble
    kappa_max::Cdouble
    use_prior_mean::Cint
    ls_prior_mu::Cdouble
    ls_prior_s2::Cdouble
    ls_prior_nu::Cdouble
    tp_hyperprior_a::Cdouble
    tp_hyperprior_b::Cdouble
    quad_nodes::Cint
    gl_max_panels::Cint
    max_iter::Cint
    tol_func::Cdouble
    tol_sol::Cdouble
    report_level::Cint
    interpolate_candidate_noise::Cint
end

"""Posterior decomposition for a Bayesian quadrature integral."""
struct BQIntegralReport
    mean::Cdouble
    variance::Cdouble
    std_dev::Cdouble
    prior_integral_variance::Cdouble
    explained_variance::Cdouble
    mean_shift_variance::Cdouble
    aleatoric_variance::Cdouble
    epistemic_variance::Cdouble
    hyperparameter_variance::Cdouble
    loo_calibration_scale::Cdouble
    tp_variance_scale::Cdouble
    condition_number::Cdouble
    effective_nugget::Cdouble
    quadrature_models::Cint
end

"""
Integral uncertainty split by source. `variance` is the historical report,
including the leave-one-out factor.
"""
struct BQUncertainty
    mean::Cdouble
    variance::Cdouble
    gp_variance::Cdouble
    observation_noise_variance::Cdouble
    hyperparameter_variance::Cdouble
    numerical_abs_tolerance::Cdouble
    loo_predictive_scale::Cdouble
    variance_model::Cdouble
    measure_mass::Cdouble
    quadrature_models::Cint
end

"""LOO summary plus the number of z-scores written separately."""
struct BQLooReport
    summary::CalibrationReport
    z_score_count::Csize_t
end

"""Result of a Bayesian quadrature hyperparameter fit (ABI 1.17)."""
struct BQFitReport
    objective::Cdouble
    log_determinant::Cdouble
    quadratic::Cdouble
    signal_variance::Cdouble
    noise_variance::Cdouble
    n_lengthscales::Cint
    optimizer_iterations::Cint
    failed_trials::Cint
end

"""`gpr_fes_config_t` (ABI 1.23); fill it with `fes_config_defaults()`."""
struct FESConfig
    struct_size::Csize_t
    kernel::Cint
    ard::Cint
end

"""`gpr_fes_rate_config_t` (ABI 1.23); `beta` must be set."""
struct FESRateConfig
    struct_size::Csize_t
    posterior_samples::Cint
    seed::UInt64
    beta::Cdouble
    credible_mass::Cdouble
    saddle_tolerance::Cdouble
end

"""`gpr_fes_rate_report_t` (ABI 1.23)."""
struct FESRateReport
    struct_size::Csize_t
    barrier_mean::Cdouble
    barrier_std::Cdouble
    barrier_lower::Cdouble
    barrier_upper::Cdouble
    prefactor_mean::Cdouble
    prefactor_std::Cdouble
    rate_mean::Cdouble
    rate_std::Cdouble
    rate_lower::Cdouble
    rate_upper::Cdouble
    samples_requested::Cint
    samples_accepted::Cint
    saddle_gradient_norm::Cdouble
end

struct NebReport
    struct_size::Csize_t
    converged::Cint
    convergence_status::Cint
    gp_used::Cint
    max_energy_image::Cint
    oracle_calls::Clong
    oracle_calls_to_convergence::Clong
    callback_calls::Clong
    outer_iterations::Clong
    hyperparameter_refits::Clong
    barrier::Cdouble
    reverse_barrier::Cdouble
    dimer_ran::Cint
    dimer_converged::Cint
    dimer_oracle_calls::Clong
    mmf_bursts::Clong
    certified::Cint
    index::Cint
    n_certificate_calls::Clong
    prior_observations::Cint
end

struct MinimizeConfig
    trust_radius::Cdouble
    conv_tol::Cdouble
    max_iter::Cint
    max_oracle_calls::Cint
    gp_train_iter::Cint
    n_initial_perturb::Cint
    perturb_scale::Cdouble
    max_move::Cdouble
    max_training_points::Cint
    fps_history::Cint
    jitter_sigma2::Cdouble
    verbose::Cint
    seed::Cuint
end

struct OciNebConfig
    use_mmf::Cint
    trigger_force::Cdouble
    trigger_factor::Cdouble
    max_steps::Clong
    alignment_cos_tol::Cdouble
    force_tolerance::Cdouble
    dimer_max_phases::Cint
    dimer_max_inner_iter::Cint
    dimer_max_rot_iter::Cint
    dimer_eval_image1::Cint
    perturb_along_tangent::Cdouble
    max_burst_displacement::Cdouble
end

struct RffSelection
    accepted::Cint
    deferred::Cint
    automatic::Cint
    features::Cint
    start_features::Cint
    limit_features::Cint
    fit_geometries::Cint
    holdout_geometries::Cint
    full_geometries::Cint
    cartesian_dimension::Cint
    joint_rows::Cint
    force_tol_fraction::Cdouble
    force_convergence_tolerance::Cdouble
    energy_tolerance::Cdouble
    force_tolerance::Cdouble
    energy_noise::Cdouble
    gradient_noise::Cdouble
    max_energy_error::Cdouble
    max_force_error::Cdouble
    max_energy_oracle_error::Cdouble
    max_force_oracle_error::Cdouble
    exact_energy_oracle_error::Cdouble
    exact_force_oracle_error::Cdouble
    exact_gram_bytes::Clonglong
    memory_cap_bytes::Clonglong
    full_gram_bytes::Clonglong
end

struct NoiseFloorReport
    sigma2_requested::Cdouble
    sigma2_floored::Cdouble
    certificate_gap::Cdouble
    sigma2_interval::Cdouble
    floor_active::Cint
    certified::Cint
end

struct LjParams
    n_atoms::Cint
    epsilon::Cdouble
    sigma::Cdouble
end

"""Options of the derivative primitives (ABI 1.20)."""
struct DerivativeOptions
    struct_size::Csize_t
    energy_unit::Cint
    length_unit::Cint
    project_rigid::Cint
    max_energy_std::Cdouble
    variance_step::Cdouble
end

"""Report of one derivative call (ABI 1.20)."""
struct DerivativeReport
    struct_size::Csize_t
    energy_unit::Cint
    length_unit::Cint
    n_points::Cint
    projected::Cint
    max_energy_std::Cdouble
    max_energy_std_point::Cint
    max_translation_residual::Cdouble
    max_rotation_residual::Cdouble
    factor_appended::Cint
end

"""Prefactor options (ABI 1.20)."""
struct HtstOptions
    struct_size::Csize_t
    enabled::Cint
    mode::Cint
    project_translation::Cint
    project_rotation::Cint
    max_measured::Cint
    omega_scale::Cdouble
    tolerance::Cdouble
    fd_step::Cdouble
    variance_step::Cdouble
end

"""One half of the harmonic rate prefactor (ABI 1.20)."""
struct HtstHalf
    struct_size::Csize_t
    status::Cint
    kind::Cint
    source::Cint
    n_coords::Cint
    n_projected::Cint
    n_modes::Cint
    n_negative::Cint
    oracle_calls::Cint
    n_measured::Cint
    converged::Cint
    ln_sum::Cdouble
    ln_sum_std::Cdouble
    imaginary_frequency::Cdouble
    omega_scale::Cdouble
end

# name => (sizeof, (field, offsetof)...)
const _LAYOUT = (
    (AtomsConfig, 48, (
        (:n_atoms_total, 0), (:is_frozen, 8), (:atom_types, 16),
        (:atomic_nrs, 24), (:positions, 32), (:actdist_fro, 40))),
    (ModelConfig, 120, (
        (:sigma2, 0), (:jitter_sigma2, 8), (:magn_sigma2, 16),
        (:const_sigma2, 24), (:prior_mu, 32), (:prior_nu, 40), (:prior_s2, 48),
        (:optim_alg, 56), (:max_iter, 60), (:tol_func, 64), (:tol_sol, 72),
        (:report_level, 80), (:tp_hyperprior_a, 88), (:tp_hyperprior_b, 96),
        (:use_zbl_prior_mean, 104), (:use_ff_prior_mean, 108),
        (:use_hssvd_backend, 112))),
    (NebConfig, 280, (
        (:mode, 0), (:conv_tol, 8), (:max_outer_iter, 16), (:max_inner_iter, 20),
        (:inner_step_size, 24), (:spring_constant, 32), (:climbing_image, 40),
        (:ci_activation_tol, 48), (:n_atoms, 56), (:use_idpp, 60),
        (:acquisition, 64), (:ucb_kappa, 72), (:evals_per_iter, 80),
        (:use_triplet, 84), (:seed, 88), (:verbose, 92), (:uncertainty_mode, 96),
        (:use_psis_laplace, 100), (:use_psis_deterministic, 104),
        (:use_delta_method, 108), (:use_zbl_prior_mean, 112), (:rff_features, 116),
        (:hyperparameter_mode, 120), (:hyperparameter_objective, 124),
        (:max_inner_iter_gp, 128), (:inner_conv_tol, 136), (:trust_metric, 144),
        (:use_adaptive_trust, 148), (:trust_radius, 152), (:trust_adaptive_A, 160),
        (:trust_adaptive_floor, 168), (:trust_t_min, 176),
        (:trust_delta_explore, 184), (:trust_half_life, 192),
        (:trust_ratio_at_limit, 200), (:scalapack_block_size, 208),
        (:scalapack_nprow, 212), (:lbfgs_max_move, 216), (:lbfgs_memory, 224),
        (:lbfgs_inverse_curvature, 232), (:lbfgs_finite_difference, 240),
        (:lbfgs_auto_scale, 248), (:lbfgs_angle_reset, 252),
        (:lbfgs_distance_reset, 256), (:reparam_period, 260), (:reparam_tol, 264),
        (:use_ff_prior_mean, 272))),
    (LocalBandConfig, 192, (
        (:fraction, 0), (:radius, 8), (:window, 16), (:trust, 24),
        (:inner_max, 32), (:refit_iters, 36), (:inner_tol_factor, 40),
        (:phase, 48), (:refit_every, 52), (:noise, 56), (:pair_cutoff, 64),
        (:pair_spacing, 72), (:far_trust, 80), (:far_refresh, 88),
        (:initial_sweep, 96), (:batch, 100), (:batch_growth, 104),
        (:batch_max, 108), (:sweep_images, 112), (:jacobi, 116),
        (:grow_radius, 120), (:safeguard, 128), (:keep_memory, 132),
        (:residual, 136), (:pair_split, 144), (:pair_tail_refresh, 152),
        (:cycles, 160), (:sweep, 164), (:force_stop_certificate, 168),
        (:certificate_step, 176), (:vibrational_stencil, 184))),
    (PeriodicBandConfig, 48, (
        (:fmax, 0), (:spring_constant, 8), (:max_move, 16), (:steps, 24),
        (:climb, 28), (:initial, 32), (:seed, 36), (:verbose, 40),
        (:convergence_norm, 44))),
    (DimerConfig, 328, (
        (:dimer_sep, 0), (:T_dimer, 8), (:conv_norm, 16), (:T_anglerot_init, 24),
        (:num_iter_initrot, 32), (:T_anglerot_gp, 40), (:num_iter_rot_gp, 48),
        (:initrot_nogp, 52), (:step_length, 56), (:max_step_length, 64),
        (:disp_max, 72), (:ratio_at_limit, 80), (:num_bigiter, 88), (:num_iter, 92),
        (:num_bigiter_initloc, 96), (:num_bigiter_initparam, 100),
        (:islarge_num_iter, 104), (:eval_image1, 108), (:divisor_T_dimer_gp, 112),
        (:use_prune, 116), (:start_prune_at, 120), (:nprune_vals, 124),
        (:prune_threshold, 128), (:cell, 136), (:gp_sigma2, 208), (:gp_jitter, 216),
        (:gp_max_iter, 224), (:uncertainty_mode, 228), (:variance_accept_tau, 232),
        (:variance_accept_tau_relative, 240), (:use_psis_laplace, 248),
        (:use_psis_deterministic, 252), (:use_delta_method, 256),
        (:use_zbl_prior_mean, 260), (:report_level, 264),
        (:es_use_adaptive_threshold, 268), (:es_threshold, 272),
        (:es_adaptive_A, 280), (:es_adaptive_floor, 288), (:es_t_min, 296),
        (:es_delta_explore, 304), (:es_half_life, 312), (:use_ff_prior_mean, 316),
        (:vibrational_stencil, 320))),
    (DimerReport, 96, (
        (:struct_size, 0), (:converged, 8), (:stop, 12), (:curvature, 16),
        (:final_force_norm, 24), (:n_force_calls, 32), (:n_gp_calls, 40),
        (:n_iterations, 48), (:max_oracle_calls, 56), (:energy_zero_level, 64),
        (:certificate_step, 72), (:n_certificate_calls, 80), (:certified, 88))),
    (MarginalLikelihoodReport, 48, (
        (:objective, 0), (:log_determinant, 8), (:quadratic, 16),
        (:signal_variance, 24), (:noise_variance, 32),
        (:n_lengthscales, 40), (:optimizer_iterations, 44))),
    (CalibrationReport, 72, (
        (:components, 0), (:nominal_probability, 8),
        (:empirical_coverage, 16), (:calibrated_coverage, 24),
        (:posterior_variance_scale, 32), (:calibration_scale, 40),
        (:mean_standardized_residual, 48), (:rms_standardized_residual, 56),
        (:mean_log_predictive_density, 64))),
    (BQConfig, 152, (
        (:dimension, 0), (:kernel, 4), (:ard, 8), (:hyper_mode, 12),
        (:magn_sigma2, 16), (:lengthscale, 24), (:extra_sigma2, 32),
        (:optimize_extra_sigma2, 40), (:jitter_sigma2, 48), (:kappa_max, 56),
        (:use_prior_mean, 64), (:ls_prior_mu, 72), (:ls_prior_s2, 80),
        (:ls_prior_nu, 88), (:tp_hyperprior_a, 96), (:tp_hyperprior_b, 104),
        (:quad_nodes, 112), (:gl_max_panels, 116), (:max_iter, 120),
        (:tol_func, 128), (:tol_sol, 136), (:report_level, 144),
        (:interpolate_candidate_noise, 148))),
    (BQIntegralReport, 112, (
        (:mean, 0), (:variance, 8), (:std_dev, 16),
        (:prior_integral_variance, 24), (:explained_variance, 32),
        (:mean_shift_variance, 40), (:aleatoric_variance, 48),
        (:epistemic_variance, 56), (:hyperparameter_variance, 64),
        (:loo_calibration_scale, 72), (:tp_variance_scale, 80),
        (:condition_number, 88), (:effective_nugget, 96),
        (:quadrature_models, 104))),
    (BQUncertainty, 80, (
        (:mean, 0), (:variance, 8), (:gp_variance, 16),
        (:observation_noise_variance, 24), (:hyperparameter_variance, 32),
        (:numerical_abs_tolerance, 40), (:loo_predictive_scale, 48),
        (:variance_model, 56), (:measure_mass, 64), (:quadrature_models, 72))),
    (BQLooReport, 80, ((:summary, 0), (:z_score_count, 72))),
    (BQFitReport, 56, (
        (:objective, 0), (:log_determinant, 8), (:quadratic, 16),
        (:signal_variance, 24), (:noise_variance, 32),
        (:n_lengthscales, 40), (:optimizer_iterations, 44),
        (:failed_trials, 48))),
    (NebReport, 128, (
        (:struct_size, 0), (:converged, 8), (:convergence_status, 12),
        (:gp_used, 16), (:max_energy_image, 20), (:oracle_calls, 24),
        (:oracle_calls_to_convergence, 32), (:callback_calls, 40),
        (:outer_iterations, 48), (:hyperparameter_refits, 56), (:barrier, 64),
        (:reverse_barrier, 72), (:dimer_ran, 80), (:dimer_converged, 84),
        (:dimer_oracle_calls, 88), (:mmf_bursts, 96), (:certified, 104),
        (:index, 108), (:n_certificate_calls, 112),
        (:prior_observations, 120))),
    (MinimizeConfig, 72, (
        (:trust_radius, 0), (:conv_tol, 8), (:max_iter, 16),
        (:max_oracle_calls, 20), (:gp_train_iter, 24), (:n_initial_perturb, 28),
        (:perturb_scale, 32), (:max_move, 40), (:max_training_points, 48),
        (:fps_history, 52), (:jitter_sigma2, 56), (:verbose, 64), (:seed, 68))),
    (OciNebConfig, 80, (
        (:use_mmf, 0), (:trigger_force, 8), (:trigger_factor, 16),
        (:max_steps, 24), (:alignment_cos_tol, 32), (:force_tolerance, 40),
        (:dimer_max_phases, 48), (:dimer_max_inner_iter, 52),
        (:dimer_max_rot_iter, 56), (:dimer_eval_image1, 60),
        (:perturb_along_tangent, 64), (:max_burst_displacement, 72))),
    (RffSelection, 168, (
        (:accepted, 0), (:deferred, 4), (:automatic, 8), (:features, 12),
        (:start_features, 16), (:limit_features, 20), (:fit_geometries, 24),
        (:holdout_geometries, 28), (:full_geometries, 32),
        (:cartesian_dimension, 36), (:joint_rows, 40),
        (:force_tol_fraction, 48), (:force_convergence_tolerance, 56),
        (:energy_tolerance, 64), (:force_tolerance, 72), (:energy_noise, 80),
        (:gradient_noise, 88), (:max_energy_error, 96), (:max_force_error, 104),
        (:max_energy_oracle_error, 112), (:max_force_oracle_error, 120),
        (:exact_energy_oracle_error, 128), (:exact_force_oracle_error, 136),
        (:exact_gram_bytes, 144), (:memory_cap_bytes, 152),
        (:full_gram_bytes, 160))),
    (NoiseFloorReport, 40, (
        (:sigma2_requested, 0), (:sigma2_floored, 8), (:certificate_gap, 16),
        (:sigma2_interval, 24), (:floor_active, 32), (:certified, 36))),
    (LjParams, 24, (
        (:n_atoms, 0), (:epsilon, 8), (:sigma, 16))),
    (DerivativeOptions, 40, (
        (:struct_size, 0), (:energy_unit, 8), (:length_unit, 12),
        (:project_rigid, 16), (:max_energy_std, 24), (:variance_step, 32))),
    (DerivativeReport, 64, (
        (:struct_size, 0), (:energy_unit, 8), (:length_unit, 12),
        (:n_points, 16), (:projected, 20), (:max_energy_std, 24),
        (:max_energy_std_point, 32), (:max_translation_residual, 40),
        (:max_rotation_residual, 48), (:factor_appended, 56))),
    (HtstOptions, 64, (
        (:struct_size, 0), (:enabled, 8), (:mode, 12),
        (:project_translation, 16), (:project_rotation, 20),
        (:max_measured, 24), (:omega_scale, 32), (:tolerance, 40),
        (:fd_step, 48), (:variance_step, 56))),
    (HtstHalf, 80, (
        (:struct_size, 0), (:status, 8), (:kind, 12), (:source, 16),
        (:n_coords, 20), (:n_projected, 24), (:n_modes, 28),
        (:n_negative, 32), (:oracle_calls, 36), (:n_measured, 40),
        (:converged, 44), (:ln_sum, 48), (:ln_sum_std, 56),
        (:imaginary_frequency, 64), (:omega_scale, 72))),
    (TrainingConfig, 32, (
        (:struct_size, 0), (:max_observations, 8),
        (:retain_rows, 16), (:retain_user_data, 24))),
)

function check_layout()
    for (T, nbytes, fields) in _LAYOUT
        sizeof(T) == nbytes ||
            error("sizeof($(T)) is $(sizeof(T)), the C API struct is $(nbytes)")
        for (name, offset) in fields
            got = fieldoffset(T, Base.fieldindex(T, name))
            got == offset ||
                error("$(T).$(name) is at $(got), the C API field is at $(offset)")
        end
    end
    return nothing
end

"""A zero value of an isbits C struct."""
function zero_struct(::Type{T}) where {T}
    field_zero(::Type{F}) where {F} =
        hasmethod(zero, Tuple{Type{F}}) ? zero(F) : zero_struct(F)
    if T isa DataType && isconcretetype(T) && T <: Tuple
        return ntuple(i -> field_zero(fieldtype(T, i)), fieldcount(T))
    end
    return T(ntuple(i -> field_zero(fieldtype(T, i)), fieldcount(T))...)
end

"""Replace fields of an isbits C struct. Values are converted to the field types."""
function with(x::T; kwargs...) where {T}
    isempty(kwargs) && return x
    names = fieldnames(T)
    vals = Any[getfield(x, i) for i in 1:fieldcount(T)]
    for (key, value) in pairs(kwargs)
        i = findfirst(==(key), names)
        i === nothing && throw(ArgumentError("$(T) has no field $(key)"))
        vals[i] = convert(fieldtype(T, i), value)
    end
    return T(vals...)
end
