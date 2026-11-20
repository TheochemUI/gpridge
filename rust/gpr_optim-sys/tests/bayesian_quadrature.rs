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
fn runtime_integral_and_sample_shape_match_the_c_reference() {
    let mut bq =
        BayesianQuadrature::new_1d(BqKernel::SquaredExponential, BqHyperMode::Marginalized)
            .expect("create BQ");
    let x = [0.0, 0.2, 0.5, 0.75, 1.0];
    let y: Vec<_> = x.iter().map(|v| v * v).collect();
    let noise = [1e-6, 2e-6, 4e-6, 8e-6, 16e-6];
    bq.train_1d(&x, &y, &noise).expect("train BQ");
    let integral = bq.integrate_1d(0.0, 1.0).expect("integrate");
    const TOLERANCE: f64 = 1e-13;
    assert!((integral.mean - 0.3357620041489735).abs() <= TOLERANCE);
    assert!((integral.variance - 6.6371206824763728e-5).abs() <= TOLERANCE);
    // A draw comes from one quadrature model, whose integral covariance cancels
    // to about five digits at the noise above; at a thousand times the noise
    // the draws agree across SIMD baselines.
    let sampling_noise = [1e-3, 2e-3, 4e-3, 8e-3, 16e-3];
    bq.train_1d(&x, &y, &sampling_noise).expect("retrain BQ");
    let limits = [0.2, 0.5, 0.8, 1.0];
    let draws = bq
        .sample_cumulative_1d(0.0, &limits, 3, 0x5eed)
        .expect("sample cumulative");
    assert_eq!(draws.len(), 3 * 4);
    let reference = [
        0.0015018204749450155,
        0.056249355804102341,
        0.15800544728856231,
        0.33069476794457892,
        0.0060328459035203837,
        0.052563530677181176,
        0.20073496803741442,
        0.38084153886485039,
        0.0083188226043919046,
        0.047020890768919618,
        0.16575933019432729,
        0.30772893288564629,
    ];
    for (actual, expected) in draws.iter().zip(reference) {
        assert!((*actual - expected).abs() <= TOLERANCE);
    }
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

fn polynomial(x: f64) -> f64 {
    6.0 * x * (1.0 - x) * (0.5 - x) + 1.5 * x * (1.0 - x)
}

#[test]
fn explicit_box_matches_the_inferred_box_when_endpoints_are_present() {
    let x = [0.0, 0.25, 0.5, 0.75, 1.0];
    let y: Vec<f64> = x.iter().copied().map(polynomial).collect();
    let noise = [0.0; 5];
    let mut inferred =
        BayesianQuadrature::new_1d(BqKernel::SquaredExponential, BqHyperMode::Marginalized)
            .expect("inferred model");
    inferred.train_1d(&x, &y, &noise).expect("inferred train");
    let mut bounded =
        BayesianQuadrature::new_1d(BqKernel::SquaredExponential, BqHyperMode::Marginalized)
            .expect("bounded model");
    bounded
        .train_bounded_1d(&x, &y, &noise, 0.0, 1.0)
        .expect("bounded train");
    let left = inferred.integrate_1d(0.0, 1.0).expect("inferred integral");
    let right = bounded.integrate_1d(0.0, 1.0).expect("bounded integral");
    assert_eq!(left.mean.to_bits(), right.mean.to_bits());
    assert_eq!(left.variance.to_bits(), right.variance.to_bits());

    let interior = [0.12, 0.31, 0.48, 0.67, 0.86];
    let interior_y: Vec<f64> = interior.iter().copied().map(polynomial).collect();
    inferred
        .train_1d(&interior, &interior_y, &noise)
        .expect("interior inferred");
    bounded
        .train_bounded_1d(&interior, &interior_y, &noise, 0.0, 1.0)
        .expect("interior bounded");
    let inferred_integral = inferred.integrate_1d(0.0, 1.0).expect("interior integral");
    let bounded_integral = bounded.integrate_1d(0.0, 1.0).expect("box integral");
    let scale = inferred_integral.mean.abs().max(bounded_integral.mean.abs()).max(1.0);
    assert!(
        (inferred_integral.mean - bounded_integral.mean).abs()
            > 128.0 * f64::EPSILON * scale
    );
    let saved = bounded_integral.mean.to_bits();
    assert!(bounded
        .train_bounded_1d(&interior, &interior_y, &noise, 0.3, 0.4)
        .is_err());
    assert_eq!(bounded.n_observations(), 5);
    assert_eq!(
        bounded.integrate_1d(0.0, 1.0).expect("unchanged").mean.to_bits(),
        saved
    );
}
