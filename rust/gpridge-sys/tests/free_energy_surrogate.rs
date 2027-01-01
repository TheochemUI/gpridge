use gpridge_sys::safe::{
    fes_config_defaults, fes_noise_from_weights, fes_rate_config_defaults, model_config_defaults,
    FesGradients, FreeEnergySurrogate,
};

// F = (x^2 - 1)^2 + y^2: minima at (+-1, 0), index-one saddle at the origin.
fn well(x: f64, y: f64) -> f64 {
    (x * x - 1.0).powi(2) + y * y
}

fn trained_well() -> FreeEnergySurrogate {
    let mut s = Vec::new();
    let mut f = Vec::new();
    let mut grad = Vec::new();
    for i in 0..7 {
        for j in 0..5 {
            let x = -1.5 + 0.5 * f64::from(i);
            let y = -1.0 + 0.5 * f64::from(j);
            s.extend([x, y]);
            f.push(well(x, y));
            grad.extend([4.0 * x * (x * x - 1.0), 2.0 * y]);
        }
    }
    let noise = vec![1e-6; f.len()];
    let grad_noise = vec![1e-6; grad.len()];
    let present = vec![true; f.len()];
    let config = fes_config_defaults().expect("FES defaults");
    let mut fes =
        FreeEnergySurrogate::new(2, &model_config_defaults(), &config, None).expect("create FES");
    fes.train(
        &s,
        &f,
        Some(&noise),
        Some(FesGradients {
            grad_f: &grad,
            noise_var: &grad_noise,
            present: &present,
        }),
    )
    .expect("train FES");
    fes
}

fn well_path() -> Vec<f64> {
    (0..9)
        .flat_map(|i| [-1.0 + 0.25 * f64::from(i), 0.0])
        .collect()
}

pub(crate) fn surrogate_predicts_the_double_well() {
    let fes = trained_well();
    assert_eq!(fes.dimension(), 2);
    assert_eq!(fes.n_observations(), 35);
    let query = [-0.7, 0.2, 0.3, -0.4];
    let (mean, gradient, variance) = fes.predict(&query, 2, true, true).expect("predict");
    let gradient = gradient.expect("gradient requested");
    let variance = variance.expect("variance requested");
    for q in 0..2 {
        let (x, y) = (query[2 * q], query[2 * q + 1]);
        assert!((mean[q] - well(x, y)).abs() < 2e-2);
        assert!((gradient[2 * q] - 4.0 * x * (x * x - 1.0)).abs() < 5e-2);
        assert!((gradient[2 * q + 1] - 2.0 * y).abs() < 5e-2);
        assert!(variance[q] >= 0.0 && variance[q] < 1e-3);
    }
    let (_, none_gradient, none_variance) = fes.predict(&query, 2, false, false).expect("predict");
    assert!(none_gradient.is_none() && none_variance.is_none());
}

pub(crate) fn rate_is_seeded_and_refuses_a_path_without_a_saddle() {
    let fes = trained_well();
    let mut config = fes_rate_config_defaults().expect("rate defaults");
    assert_eq!(config.posterior_samples, 2048);
    config.posterior_samples = 256;
    config.seed = 17;
    config.beta = 4.0;
    let path = well_path();
    let report = fes
        .rate_path(&path, 9, 0, 8, &[1.0, 1.0], &config)
        .expect("rate");
    assert_eq!(report.samples_requested, 256);
    assert!(report.samples_accepted >= 231);
    assert!((report.barrier_mean - 1.0).abs() < 0.05);
    assert!(report.rate_lower <= report.rate_mean && report.rate_mean <= report.rate_upper);
    assert_eq!(config.saddle_tolerance, 1e-6);
    assert!(report.saddle_gradient_norm <= config.saddle_tolerance);
    let again = fes
        .rate_path(&path, 9, 0, 8, &[1.0, 1.0], &config)
        .expect("rate");
    assert_eq!(again.rate_mean.to_bits(), report.rate_mean.to_bits());

    let uphill = [-1.0, 0.0, -1.0, 0.4, -1.0, 0.8];
    let err = fes
        .rate_path(&uphill, 3, 0, 2, &[1.0, 1.0], &config)
        .unwrap_err();
    assert_eq!(err.status, gpridge_sys::GPR_ERR_NOT_CONVERGED as i32);
    let err = fes.rate_path(&path, 9, 0, 8, &[1.0], &config).unwrap_err();
    assert_eq!(err.status, gpridge_sys::GPR_ERR_INVALID_ARG as i32);
    config.beta = 0.0;
    let err = fes
        .rate_path(&path, 9, 0, 8, &[1.0, 1.0], &config)
        .unwrap_err();
    assert_eq!(err.status, gpridge_sys::GPR_ERR_INVALID_ARG as i32);
}

pub(crate) fn noise_from_weights_and_invalid_construction() {
    let noise = fes_noise_from_weights(&[4.0, 2.0, 1.0], 0.01, 0.1).expect("noise");
    assert_eq!(noise, vec![0.01, 0.02, 0.04]);
    assert!(fes_noise_from_weights(&[1.0, -1.0], 0.01, 0.1).is_err());
    let config = fes_config_defaults().expect("FES defaults");
    assert!(FreeEnergySurrogate::new(0, &model_config_defaults(), &config, None).is_err());
}
