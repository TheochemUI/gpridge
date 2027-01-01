//! Every gpr_bq_* function is reached through the safe wrapper with a
//! closed-form value. The scenario is one noiseless observation (x0 = 0.3,
//! y = 1.5) of a squared-exponential process with signal variance 2 and
//! length scale 0.5 and no mean basis. The same constants are pinned in the C,
//! C++, Python, R, Julia and Fortran tests.

use gpridge_sys as raw;
use gpridge_sys::safe::{BayesianQuadrature, BqBasis, BqConfig, BqHyperMode, BqKernel};

const CLOSED_FORM: f64 = 1e-10;

fn config() -> BqConfig {
    BqConfig {
        dimension: 1,
        kernel: BqKernel::SquaredExponential,
        hyper_mode: BqHyperMode::Fixed,
        magn_sigma2: 2.0,
        lengthscale: 0.5,
        use_prior_mean: false,
        ..BqConfig::default()
    }
}

fn scenario() -> BayesianQuadrature {
    let mut bq = BayesianQuadrature::new(&config()).expect("create");
    bq.train_1d(&[0.3], &[1.5], &[0.0]).expect("train");
    bq
}

fn predict(bq: &BayesianQuadrature, query: f64) -> (f64, f64) {
    let (mean, variance) = bq.predict_batch(&[query], 1, true).expect("predict");
    (mean[0], variance.expect("variance")[0])
}

fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= CLOSED_FORM,
        "{actual} differs from {expected}"
    );
}

pub(crate) fn construction_and_handle_queries() {
    let bq = BayesianQuadrature::new_nd(3, BqKernel::SquaredExponential, true, BqHyperMode::Fixed)
        .expect("create");
    assert_eq!(bq.dimension(), 3);
    assert_eq!(bq.n_lengthscales(), 3);
    assert_eq!(bq.n_observations(), 0);
    let shared =
        BayesianQuadrature::new_nd(3, BqKernel::SquaredExponential, false, BqHyperMode::Fixed)
            .expect("create");
    assert_eq!(shared.n_lengthscales(), 1);
    let invalid = BayesianQuadrature::new(&BqConfig {
        dimension: 0,
        ..config()
    });
    assert_eq!(
        invalid.err().expect("dimension 0 is rejected").status,
        raw::GPR_ERR_INVALID_ARG as i32
    );
}

pub(crate) fn prediction_matches_the_single_observation_closed_form() {
    let bq = scenario();
    let (mean, variance) = predict(&bq, 0.3);
    near(mean, 1.5);
    near(variance, 0.0);
    let (mean, variance) = predict(&bq, 0.8);
    near(mean, 0.9097959895689501);
    near(variance, 1.2642411176571153);
}

pub(crate) fn kernel_mean_and_double_integral_match_erf_closed_forms() {
    let bq = scenario();
    let z = bq
        .kernel_mean_training(&[0.0], &[1.0])
        .expect("kernel mean");
    near(z[0], 1.6167507298728494);
    let explicit = bq
        .kernel_mean(&[0.0], &[1.0], &[0.3], 1)
        .expect("kernel mean");
    assert_eq!(explicit[0], z[0]);
    near(
        bq.kernel_double_integral(&[0.0], &[1.0]).expect("omega"),
        1.527911309881829,
    );
}

pub(crate) fn hyperparameter_setters_and_getters_keep_closed_form_values() {
    let mut bq = scenario();
    assert_eq!(bq.magn_sigma2().unwrap(), 2.0);
    assert_eq!(bq.extra_sigma2().unwrap(), 0.0);
    assert_eq!(bq.lengthscales().unwrap(), vec![0.5]);

    bq.set_lengthscales(&[0.25]).unwrap();
    assert_eq!(bq.lengthscales().unwrap(), vec![0.25]);
    assert_eq!(bq.magn_sigma2().unwrap(), 2.0);
    near(predict(&bq, 0.8).0, 0.20300292485491905);

    bq.set_magn_sigma2(3.0).unwrap();
    assert_eq!(bq.magn_sigma2().unwrap(), 3.0);
    assert_eq!(bq.lengthscales().unwrap(), vec![0.25]);
    near(predict(&bq, 0.8).1, 2.9450530833337973);

    bq.set_extra_sigma2(0.5).unwrap();
    assert_eq!(bq.extra_sigma2().unwrap(), 0.5);
    let (mean, variance) = predict(&bq, 0.3);
    near(mean, 1.2857142857142858);
    near(variance, 0.4285714285714284);

    let invalid = raw::GPR_ERR_INVALID_ARG as i32;
    assert_eq!(bq.set_lengthscales(&[-1.0]).unwrap_err().status, invalid);
    assert_eq!(bq.set_magn_sigma2(0.0).unwrap_err().status, invalid);
    assert_eq!(bq.set_extra_sigma2(-0.5).unwrap_err().status, invalid);
    assert_eq!(bq.magn_sigma2().unwrap(), 3.0);
}

pub(crate) fn signal_variance_keeps_trained_ard_lengthscales() {
    let mut bq = BayesianQuadrature::new(&BqConfig {
        dimension: 2,
        ard: true,
        hyper_mode: BqHyperMode::MarginalLikelihood,
        magn_sigma2: 0.0,
        ..BqConfig::default()
    })
    .expect("create");
    let x: [f64; 12] = [
        0.10, 0.15, 0.85, 0.20, 0.30, 0.80, 0.70, 0.75, 0.50, 0.45, 0.05, 0.60,
    ];
    let y: Vec<f64> = x
        .chunks(2)
        .map(|p| (6.0 * p[0]).sin() + 0.2 * p[1])
        .collect();
    bq.train(&x, &y, &[1e-6; 6], 6).expect("train");
    let trained = bq.lengthscales().unwrap();
    assert!((trained[0] - trained[1]).abs() > 1e-3);
    bq.set_magn_sigma2(2.5).unwrap();
    assert_eq!(bq.lengthscales().unwrap(), trained);
    let signal = bq.magn_sigma2().unwrap();
    bq.set_lengthscales(&trained).unwrap();
    assert_eq!(bq.magn_sigma2().unwrap(), signal);
}

pub(crate) fn reset_drops_observations_and_applies_the_new_configuration() {
    let mut bq = scenario();
    assert_eq!(bq.n_observations(), 1);
    bq.reset(&BqConfig {
        dimension: 2,
        ard: true,
        ..config()
    })
    .unwrap();
    assert_eq!(bq.n_observations(), 0);
    assert_eq!(bq.dimension(), 2);
    assert_eq!(bq.n_lengthscales(), 2);
    assert_eq!(
        bq.integrate(&[0.0, 0.0], &[1.0, 1.0]).unwrap_err().status,
        raw::GPR_ERR_NOT_TRAINED as i32
    );
    let rejected = bq.reset(&BqConfig {
        dimension: 0,
        ..config()
    });
    assert_eq!(
        rejected.unwrap_err().status,
        raw::GPR_ERR_INVALID_ARG as i32
    );
    assert_eq!(bq.dimension(), 2);
}

pub(crate) fn basis_selection_round_trips_and_returns_the_enum() {
    let bq = scenario();
    assert_eq!(bq.basis().unwrap(), BqBasis::FollowConfig);
    for wanted in [BqBasis::Constant, BqBasis::None, BqBasis::FollowConfig] {
        bq.set_basis(wanted).unwrap();
        assert_eq!(bq.basis().unwrap(), wanted);
    }
    assert_eq!(
        bq.set_basis(BqBasis::Affine).unwrap_err().status,
        raw::GPR_ERR_INVALID_ARG as i32
    );
    assert_eq!(bq.basis().unwrap(), BqBasis::FollowConfig);
}

pub(crate) fn measures_integrate_a_constant_exactly_with_the_constant_basis() {
    let mut bq = BayesianQuadrature::new(&BqConfig {
        use_prior_mean: true,
        ..config()
    })
    .unwrap();
    bq.train_1d(&[0.2, 0.5, 0.8], &[3.7; 3], &[0.0; 3]).unwrap();
    let gaussian = raw::gpr_bq_measure_kind_t_GPR_BQ_MEASURE_GAUSSIAN as i32;
    let lebesgue = raw::gpr_bq_measure_kind_t_GPR_BQ_MEASURE_LEBESGUE_BOX as i32;
    let uniform = raw::gpr_bq_measure_kind_t_GPR_BQ_MEASURE_UNIFORM_BOX as i32;
    let (mean, _, mass) = bq
        .integrate_measure(gaussian, &[0.0], &[2.0], &[0.4], &[0.09])
        .unwrap();
    assert!((mean - 3.7).abs() < 1e-12);
    assert_eq!(mass, 1.0);
    let (mean, _, mass) = bq
        .integrate_measure(lebesgue, &[0.0], &[2.0], &[], &[])
        .unwrap();
    assert!((mean - 7.4).abs() < 1e-12);
    assert_eq!(mass, 2.0);
    let (mean, _, _) = bq
        .integrate_measure(uniform, &[0.0], &[2.0], &[], &[])
        .unwrap();
    assert!((mean - 3.7).abs() < 1e-12);
    let report = bq
        .integrate_uncertainty(gaussian, &[0.0], &[2.0], &[0.4], &[0.09])
        .unwrap();
    assert!((report.mean - 3.7).abs() < 1e-12);
    assert_eq!(report.measure_mass, 1.0);
    assert!(report.variance >= 0.0);
}

pub(crate) fn affine_basis_integrates_an_affine_function_exactly() {
    let mut bq = BayesianQuadrature::new(&config()).unwrap();
    bq.set_basis(BqBasis::Affine).unwrap();
    bq.train_1d(&[0.1, 0.4, 0.9], &[1.3, 1.9, 2.9], &[0.0; 3])
        .unwrap();
    let gaussian = raw::gpr_bq_measure_kind_t_GPR_BQ_MEASURE_GAUSSIAN as i32;
    let (mean, variance, _) = bq
        .integrate_measure(gaussian, &[0.0], &[1.0], &[0.5], &[0.04])
        .unwrap();
    assert!((mean - 2.1).abs() < 1e-12);
    assert!(variance >= 0.0);
}

pub(crate) fn append_and_fit_hyperparameters_report_their_results() {
    let mut bq = BayesianQuadrature::new(&BqConfig {
        magn_sigma2: 1.0,
        lengthscale: 0.4,
        ..config()
    })
    .unwrap();
    bq.train_1d(&[0.0, 0.3, 0.6], &[0.0, 0.09, 0.36], &[1e-8; 3])
        .unwrap();
    bq.append(&[0.9, 1.0], &[0.81, 1.0], &[1e-8; 2], 2, false)
        .unwrap();
    assert_eq!(bq.n_observations(), 5);
    assert_eq!(bq.lengthscales().unwrap(), vec![0.4]);
    assert!((predict(&bq, 1.0).0 - 1.0).abs() < 1e-5);
    let (report, fitted) = bq
        .fit_hyperparameters(BqHyperMode::MarginalLikelihood)
        .unwrap();
    assert_eq!(report.n_lengthscales, 1);
    assert_eq!(report.failed_trials, 0);
    assert_eq!(fitted, bq.lengthscales().unwrap());
    assert_eq!(report.signal_variance, bq.magn_sigma2().unwrap());
    assert!(report.objective.is_finite());
    bq.append(&[0.5], &[0.25], &[1e-8], 1, true).unwrap();
    assert_eq!(bq.n_observations(), 6);
    assert!(bq.append(&[0.5], &[0.25, 0.3], &[0.0], 1, false).is_err());
    assert_eq!(bq.n_observations(), 6);
}

pub(crate) fn batch_selection_agrees_with_candidate_reductions() {
    let mut bq = BayesianQuadrature::new(&BqConfig {
        use_prior_mean: true,
        ..config()
    })
    .unwrap();
    bq.train_1d(&[0.1, 0.9], &[0.2, 0.4], &[1e-6; 2]).unwrap();
    let candidates = [0.15, 0.5, 0.52, 0.95];
    let reductions = bq
        .candidate_variance_reduction(&[0.0], &[1.0], &candidates, 4, None)
        .unwrap();
    let selection = bq
        .select_batch_candidates(&[0.0], &[1.0], &candidates, 4, None, 2)
        .unwrap();
    let best = reductions.iter().enumerate().fold(
        0,
        |best, (i, v)| if *v > reductions[best] { i } else { best },
    );
    assert_eq!(selection.indices[0] as usize, best);
    assert!((selection.reductions[0] - reductions[best]).abs() < 1e-12);
    assert_ne!(selection.indices[1], selection.indices[0]);
    assert!(selection.reductions[1] <= selection.reductions[0] + 1e-12);
}

pub(crate) fn cumulative_loo_and_integrals_are_reachable() {
    let mut bq = BayesianQuadrature::new(&BqConfig {
        use_prior_mean: true,
        ..config()
    })
    .unwrap();
    bq.train_1d(
        &[0.0, 0.25, 0.5, 0.75, 1.0],
        &[-0.6, -0.1, 0.4, 0.9, 1.4],
        &[0.0, 1e-4, 2e-4, 1e-4, 0.0],
    )
    .unwrap();
    let integral = bq.integrate(&[0.0], &[1.0]).unwrap();
    let report = bq.integrate_report(&[0.0], &[1.0]).unwrap();
    assert_eq!(report.mean, integral.mean);
    let cumulative = bq
        .integrate_cumulative(&[0.0], &[0.25, 0.75, 1.0], 3)
        .unwrap();
    assert_eq!(cumulative.mean.len(), 3);
    assert!((cumulative.covariance[8] - integral.variance).abs() < 1e-10);
    let first = bq
        .sample_cumulative(&[0.0], &[0.25, 0.75, 1.0], 3, 4, 7)
        .unwrap();
    let second = bq
        .sample_cumulative(&[0.0], &[0.25, 0.75, 1.0], 3, 4, 7)
        .unwrap();
    assert_eq!(first, second);
    assert_eq!(first.len(), 12);
    let summary = bq.calibrate_loo(0.9).unwrap();
    assert_eq!(summary.components, 5);
    let scores = bq.calibrate_loo_scores(0.9).unwrap();
    assert_eq!(scores.z_scores.len(), 5);
}

pub(crate) fn explicit_box_is_stored_and_checked_for_appended_rows() {
    let mut bq = BayesianQuadrature::new(&BqConfig {
        use_prior_mean: true,
        ..config()
    })
    .expect("create");
    bq.train_bounded(
        &[0.2, 0.5, 0.8],
        &[3.7, 3.7, 3.7],
        &[0.0, 0.0, 0.0],
        &[0.0],
        &[2.0],
        3,
    )
    .expect("bounded training");
    assert_eq!(bq.n_observations(), 3);
    let integral = bq.integrate(&[0.0], &[2.0]).expect("integrate");
    assert!((integral.mean - 7.4).abs() <= 1e-12);
    let invalid = raw::GPR_ERR_INVALID_ARG as i32;
    assert_eq!(
        bq.append(&[2.5], &[3.7], &[0.0], 1, false)
            .unwrap_err()
            .status,
        invalid
    );
    assert_eq!(bq.n_observations(), 3);
    drop(bq);
}
