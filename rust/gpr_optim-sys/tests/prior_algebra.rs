use gpr_optim_sys::safe::{
    check_abi, learn_expert_weights, merge_experts, model_config_defaults, prior_evaluations,
    Atoms, ExpertMergeRule, KernelExpr, KohKernel, KohModel, Model, Potential, PriorExpr,
};
use gpr_optim_sys as gpr;
use std::sync::Mutex;

#[test]
fn composed_kernel_matches_sympy_reference() {
    check_abi().expect("ABI 1.15 check");
    let lengths = [0.8, 1.1];
    let se = KernelExpr::squared_exponential(&lengths, 1.3).expect("se");
    let mat = KernelExpr::matern52(&lengths, 0.7).expect("matern52");
    let prod = se.product(&mat).expect("product");
    let block = prod
        .covariance(&[0.3, -0.2], 1, &[-0.1, 0.4], 1, 2, -1, -1)
        .expect("covariance");
    assert_eq!(block.len(), 1);
    assert!((block[0] - 0.47194768569433471).abs() < 1e-12);
}

#[test]
fn koh_and_expert_merges_roundtrip() {
    let x_low = [-0.8, -0.6, -0.2, 0.3, 0.1, -0.5, 0.5, 0.2, 0.7, -0.4];
    let e_low = [1.0, 2.0, -0.5, 1.5, 0.8];
    let x_high = [-0.8, -0.6, 0.1, -0.5, 0.7, -0.4];
    let e_high = [2.1, -0.9, 1.7];

    let koh = KohModel::new(KohKernel::SquaredExponential, KohKernel::Matern52, true, true, false, 1.0, 1e-8, 1e-8)
        .expect("create koh");
    koh.fit_scalar(&x_low, &e_low, 5, &x_high, &e_high, 3, 2, true)
        .expect("fit koh");
    let rho = koh.rho().expect("rho");
    assert!(rho.is_finite());
    let (mean, var) = koh.predict_scalar(&x_high, 3, 2).expect("predict koh");
    assert_eq!(mean.len(), 3);
    assert_eq!(var.len(), 3);
    assert!((mean[0] - e_high[0]).abs() < 1e-3);

    let (bcm_m, bcm_v) = merge_experts(
        ExpertMergeRule::Bcm,
        &[1.0, 3.0],
        &[0.5, 0.5],
        None,
        2.0,
        1.0,
    )
    .expect("bcm");
    assert!((bcm_m - 2.0).abs() < 1e-12);
    assert!(bcm_v > 0.0);

    let targets = [1.0, 2.0, 3.0, 4.0];
    let cal_means = [1.01, 5.0, 1.99, 5.0, 3.02, 5.0, 3.98, 5.0];
    let cal_vars = [0.02, 0.05, 0.02, 0.05, 0.02, 0.05, 0.02, 0.05];
    let w = learn_expert_weights(&targets, &cal_means, &cal_vars, 4, 2).expect("learn weights");
    assert!((w[0] + w[1] - 1.0).abs() < 1e-12);
    assert!(w[0] > 0.85);

    let _prior = PriorExpr::mean_constant(-2.5)
        .expect("constant prior")
        .with_kernel(&se_iso())
        .expect("with kernel");
}

fn se_iso() -> KernelExpr {
    KernelExpr::squared_exponential(&[0.9], 1.1).expect("iso se")
}

// Shared cross-binding fixture: mirrors the C tests in
// tests/gpr/capi/CapiPriorAlgebraTest.cpp (atoms_simple(2), sigma2 = 1e-8,
// library defaults otherwise). The pinned doubles are the C++ reference
// implementation's output captured from the same build. GP-training tests
// serialize on PRIOR_TEST_LOCK so the process-global prior evaluation
// counter stays deterministic.
static PRIOR_TEST_LOCK: Mutex<()> = Mutex::new(());

const FIXTURE_R: [f64; 12] = [0.0, 0.0, 0.0, 1.10, 0.0, 0.0, 0.0, 0.0, 0.0, 1.25, 0.0, 0.0];
const FIXTURE_E: [f64; 2] = [-0.8, -0.95];
const FIXTURE_G: [f64; 12] = [-1.2, 0.0, 0.0, 1.2, 0.0, 0.0, 0.4, 0.0, 0.0, -0.4, 0.0, 0.0];
const FIXTURE_QUERY: [f64; 6] = [0.0, 0.0, 0.0, 1.18, 0.0, 0.0];

fn fixture_model(atoms: &Atoms, prior: Option<&PriorExpr>) -> Model {
    let mut config = model_config_defaults();
    config.sigma2 = 1e-8;
    let mut model = Model::create(gpr::gpr_model_type_t_GPR_MODEL_GP).expect("create model");
    model.init(&config, atoms).expect("init model");
    if let Some(p) = prior {
        model.set_prior(p).expect("set prior");
    }
    model
        .train(&FIXTURE_R, &FIXTURE_E, &FIXTURE_G, 2, 6)
        .expect("train model");
    model
}

#[test]
fn mean_constant_prior_matches_cpp_reference() {
    let _guard = PRIOR_TEST_LOCK.lock().unwrap();
    let atoms = Atoms::simple(2).expect("atoms");
    let prior = PriorExpr::mean_constant(-4.25).expect("constant prior");
    let model = fixture_model(&atoms, Some(&prior));

    let (energy, gradient) = model.predict(&FIXTURE_QUERY).expect("predict");
    assert!((energy - -0.87040865435168646).abs() < 1e-12, "energy {energy}");
    assert!((gradient[0] - 1.4084846859597875).abs() < 1e-12);
    assert!((gradient[3] - -1.4084846859597875).abs() < 1e-12);

    // Far from the data the posterior reverts to the constant prior mean.
    let (far_energy, _) = model
        .predict(&[0.0, 0.0, 0.0, 50.0, 0.0, 0.0])
        .expect("predict far");
    assert!((far_energy - -4.25).abs() < 1e-3, "far energy {far_energy}");
}

#[test]
fn mean_linear_prior_matches_cpp_reference() {
    let _guard = PRIOR_TEST_LOCK.lock().unwrap();
    let atoms = Atoms::simple(2).expect("atoms");
    let slope = [0.25, -0.4, 0.15, -0.25, 0.4, -0.15];
    let intercept = -2.3;
    let r_train = [
        0.1, 0.2, -0.3, 0.5, -0.1, 0.4, -0.2, 0.3, 0.1, -0.4, 0.2, 0.6, 0.3, -0.1, 0.2, 0.1,
        -0.3, 0.2,
    ];
    let mut e_train = [0.0f64; 3];
    let mut g_train = [0.0f64; 18];
    for i in 0..3 {
        let mut dot = 0.0;
        for j in 0..6 {
            dot += slope[j] * r_train[6 * i + j];
            g_train[6 * i + j] = slope[j];
        }
        e_train[i] = dot + intercept;
    }

    let prior = PriorExpr::mean_linear(&slope, intercept).expect("linear prior");
    let mut config = model_config_defaults();
    config.sigma2 = 1e-8;
    let mut model = Model::create(gpr::gpr_model_type_t_GPR_MODEL_GP).expect("create model");
    model.init(&config, &atoms).expect("init model");
    model.set_prior(&prior).expect("set prior");
    model
        .train(&r_train, &e_train, &g_train, 3, 6)
        .expect("train model");

    let query = [1.2, -0.8, 0.5, 9.4, -1.1, 0.7];
    let (energy, gradient) = model.predict(&query).expect("predict");
    assert!((energy - -4.5).abs() < 1e-8, "energy {energy}");
    for j in 0..6 {
        assert!((gradient[j] - slope[j]).abs() < 1e-8, "gradient[{j}]");
    }
}

#[test]
fn mean_rgpot_prior_matches_cpp_reference() {
    let _guard = PRIOR_TEST_LOCK.lock().unwrap();
    let atoms = Atoms::simple(2).expect("atoms");
    let prior = PriorExpr::mean_rgpot("lj", 1.0).expect("rgpot prior");
    let model = fixture_model(&atoms, Some(&prior));

    let (energy, gradient) = model.predict(&FIXTURE_QUERY).expect("predict");
    assert!((energy - -0.82280506332880321).abs() < 1e-12, "energy {energy}");
    assert!((gradient[0] - 2.2249136732771033).abs() < 1e-12);
    assert!((gradient[3] - -2.2249136732771033).abs() < 1e-12);
}

#[test]
fn mean_potential_prior_matches_cpp_reference() {
    let _guard = PRIOR_TEST_LOCK.lock().unwrap();
    unsafe extern "C" fn harmonic(
        n_atoms: std::os::raw::c_long,
        positions: *const f64,
        _atomic_nrs: *const std::os::raw::c_int,
        forces: *mut f64,
        energy: *mut f64,
        _energy_noise_rms: *mut f64,
        _box: *const f64,
        _user: *mut std::os::raw::c_void,
    ) {
        let n = (3 * n_atoms) as usize;
        let r = std::slice::from_raw_parts(positions, n);
        let f = std::slice::from_raw_parts_mut(forces, n);
        let mut e = 0.0;
        for i in 0..n {
            e += 0.5 * r[i] * r[i];
            f[i] = -r[i];
        }
        *energy = e;
    }

    let atoms = Atoms::simple(2).expect("atoms");
    let pot = unsafe { Potential::from_force_raw(Some(harmonic), std::ptr::null_mut()) }
        .expect("potential");
    let prior = PriorExpr::mean_potential(&pot, &atoms, 1.0).expect("potential prior");
    let model = fixture_model(&atoms, Some(&prior));

    let (energy, gradient) = model.predict(&FIXTURE_QUERY).expect("predict");
    assert!((energy - -0.86075669406507527).abs() < 1e-12, "energy {energy}");
    assert!((gradient[0] - 3.420814666294528).abs() < 1e-12);
    assert!((gradient[3] - -2.2408146662945283).abs() < 1e-12);
}

#[test]
fn with_kernel_composes_prior_and_kernel() {
    let _guard = PRIOR_TEST_LOCK.lock().unwrap();
    let atoms = Atoms::simple(2).expect("atoms");
    let kernel = KernelExpr::squared_exponential(&[0.8, 1.1, 0.8, 1.1, 0.8, 1.1], 1.3)
        .expect("kernel");
    let prior = PriorExpr::mean_constant(-4.25)
        .expect("constant prior")
        .with_kernel(&kernel)
        .expect("with kernel");
    let model = fixture_model(&atoms, Some(&prior));

    let (energy, gradient) = model.predict(&FIXTURE_QUERY).expect("predict");
    // The composed prior kernel is stored on the model; the trained
    // posterior matches the bare constant-mean prior on this fixture.
    assert!((energy - -0.87040865435168646).abs() < 1e-12, "energy {energy}");
    assert!((gradient[0] - 1.4084846859597875).abs() < 1e-12);
    assert!((gradient[3] - -1.4084846859597875).abs() < 1e-12);
}

#[test]
fn multifidelity_covariance_matches_cpp_reference() {
    let low = KernelExpr::squared_exponential(&[0.8, 1.1], 1.3).expect("low");
    let delta = KernelExpr::matern52(&[0.8, 1.1], 0.7).expect("delta");
    let prior = PriorExpr::multifidelity(0.6, &low, &delta).expect("multifidelity");
    let left = [0.3, -0.2];
    let right = [-0.1, 0.4];

    let cov00 = prior
        .multifidelity_covariance(0, 0, &left, 1, &left, 1, 2, -1, -1)
        .expect("cov00");
    let cov01 = prior
        .multifidelity_covariance(0, 1, &left, 1, &right, 1, 2, -1, -1)
        .expect("cov01");
    let cov11 = prior
        .multifidelity_covariance(1, 1, &right, 1, &right, 1, 2, -1, -1)
        .expect("cov11");
    assert!((cov00[0] - 1.3).abs() < 1e-12);
    assert!((cov01[0] - 0.59320117384984894).abs() < 1e-12);
    assert!((cov11[0] - 1.1679999999999999).abs() < 1e-12);

    // Analytic Kennedy-O'Hagan structure against the kernel algebra.
    let k_low_lr = low
        .covariance(&left, 1, &right, 1, 2, -1, -1)
        .expect("k_low_lr");
    let k_low_rr = low
        .covariance(&right, 1, &right, 1, 2, -1, -1)
        .expect("k_low_rr");
    let k_delta_rr = delta
        .covariance(&right, 1, &right, 1, 2, -1, -1)
        .expect("k_delta_rr");
    assert!((cov01[0] - 0.6 * k_low_lr[0]).abs() < 1e-12);
    assert!((cov11[0] - (0.36 * k_low_rr[0] + k_delta_rr[0])).abs() < 1e-12);
}

#[test]
fn prior_evaluations_accounting() {
    let _guard = PRIOR_TEST_LOCK.lock().unwrap();
    let atoms = Atoms::simple(2).expect("atoms");
    let prior = PriorExpr::mean_rgpot("lj", 1.0).expect("rgpot prior");
    let before = prior_evaluations();
    let model = fixture_model(&atoms, Some(&prior));
    let after_train = prior_evaluations();
    // Training evaluates the prior surface once per observation and channel.
    assert_eq!(after_train - before, 6, "prior evaluations during training");
    model.predict(&FIXTURE_QUERY).expect("predict");
    assert_eq!(prior_evaluations() - before, 7, "prior evaluations total");
}

#[test]
fn prior_destroy_releases_handle() {
    {
        let prior = PriorExpr::mean_constant(-4.25).expect("constant prior");
        let kernel = se_iso();
        let _composed = prior.with_kernel(&kernel).expect("with kernel");
        // Both handles drop here: gpr_prior_destroy runs under Drop.
    }
    // The library stays sound after the handles are gone.
    let (mean, variance) = merge_experts(
        ExpertMergeRule::Poe,
        &[1.0, 3.0],
        &[0.5, 0.5],
        None,
        0.0,
        1.0,
    )
    .expect("poe after destroy");
    assert!((mean - 2.0).abs() < 1e-12);
    assert!((variance - 0.25).abs() < 1e-12);
}
