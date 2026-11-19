use gpr_optim_sys::safe::{BayesianQuadrature, BqConfig, BqHyperMode, BqKernel};

#[test]
fn one_dimensional_constructor_uses_safe_defaults() {
    let bq = BayesianQuadrature::new_1d(BqKernel::SquaredExponential, BqHyperMode::Marginalized)
        .expect("create one-dimensional BQ");
    assert_eq!(bq.dimension(), 1);
}

fn trained_1d() -> BayesianQuadrature {
    let config = BqConfig {
        dimension: 1,
        kernel: BqKernel::SquaredExponential,
        hyper_mode: BqHyperMode::Fixed,
        magn_sigma2: 1.0,
        lengthscale: 0.28,
        use_prior_mean: false,
        interpolate_candidate_noise: true,
        ..BqConfig::default()
    };
    let mut bq = BayesianQuadrature::new(&config).expect("create BQ");
    let x = [0.0, 0.2, 0.5, 0.75, 1.0];
    let y: Vec<_> = x.iter().map(|v| v * v).collect();
    // Deliberately non-constant: the safe binding must preserve heteroscedastic noise.
    let noise = [1e-6, 2e-6, 4e-6, 8e-6, 16e-6];
    bq.train_1d(&x, &y, &noise).expect("train BQ");
    bq
}

#[test]
fn heteroscedastic_training_integration_and_loo_scores() {
    let bq = trained_1d();
    assert_eq!(bq.dimension(), 1);
    assert_eq!(bq.n_observations(), 5);

    let integral = bq.integrate_1d(0.0, 1.0).expect("integrate");
    assert!(integral.mean.is_finite());
    assert!(integral.variance >= 0.0);

    let loo = bq.calibrate_loo_scores(0.8).expect("LOO scores");
    assert_eq!(loo.z_scores.len(), 5);
    assert_eq!(loo.summary.components, 5);
    assert!(loo.z_scores.iter().all(|z| z.is_finite()));
}

#[test]
fn cumulative_1d_convenience_and_seeded_sampling_are_deterministic() {
    let bq = trained_1d();
    let limits = [0.2, 0.5, 0.8, 1.0];
    let cumulative = bq
        .integrate_cumulative_1d(0.0, &limits)
        .expect("cumulative integration");
    assert_eq!(cumulative.mean.len(), limits.len());
    assert_eq!(cumulative.covariance.len(), limits.len() * limits.len());

    let first = bq
        .sample_cumulative_1d(0.0, &limits, 3, 0x5eed)
        .expect("first sample");
    let second = bq
        .sample_cumulative_1d(0.0, &limits, 3, 0x5eed)
        .expect("second sample");
    assert_eq!(first.len(), 3 * limits.len());
    let first_bytes: Vec<_> = first.iter().flat_map(|x| x.to_ne_bytes()).collect();
    let second_bytes: Vec<_> = second.iter().flat_map(|x| x.to_ne_bytes()).collect();
    assert_eq!(first_bytes, second_bytes);
}

#[test]
fn cumulative_nd_and_candidate_noise_interpolation_or_override() {
    let bq = trained_1d();
    let cumulative = bq
        .integrate_cumulative(&[0.0], &[0.25, 0.5, 0.75], 3)
        .expect("ND cumulative integration");
    assert_eq!(cumulative.mean.len(), 3);

    let candidates = [0.1, 0.4, 0.9];
    let interpolated = bq
        .candidate_variance_reduction_1d(0.0, 1.0, &candidates, None)
        .expect("interpolated candidate noise");
    let overrides = [0.1, 0.1, 0.1];
    let overridden = bq
        .candidate_variance_reduction_1d(0.0, 1.0, &candidates, Some(&overrides))
        .expect("overridden candidate noise");
    assert_eq!(interpolated.len(), 3);
    assert_eq!(overridden.len(), 3);
    assert_ne!(interpolated, overridden);

    let selected = bq
        .select_batch_candidates(&[0.0], &[1.0], &candidates, 3, None, 2)
        .expect("candidate batch");
    assert_eq!(selected.indices.len(), 2);
    assert_eq!(selected.reductions.len(), 2);
}
