use std::os::raw::{c_double, c_int, c_long, c_void};
use std::ptr;

use gpr_optim_sys as gpr;
use gpr_optim_sys::safe;

/// Optimizer iterations of the five-row Lennard-Jones fit at max_iter = 25:
/// the MAP fit, and the marginal-likelihood fit that follows it. Rgmin counts
/// the SCG steps plus the L-BFGS fallback; the builtin SCG has no fallback.
/// The crate has no build query, but each optimizer ends this fit with its
/// own stop reason: rgmin with "library", the builtin SCG with "tolerances".
/// Any other reason fails, so neither pair is accepted for the other
/// optimizer.
struct FitPins {
    map: i32,
    marginal_likelihood: i32,
}

fn fit_pins(stop_reason: &str) -> FitPins {
    match stop_reason {
        "library" => FitPins {
            map: 18,
            marginal_likelihood: 28,
        },
        "tolerances" => FitPins {
            map: 14,
            marginal_likelihood: 18,
        },
        other => panic!("unpinned fit stop reason {other:?}"),
    }
}

extern "C" fn morse_force_with_uncertainty(
    n_atoms: c_long,
    r: *const c_double,
    _atomic_nrs: *const c_int,
    f: *mut c_double,
    energy: *mut c_double,
    energy_noise_rms: *mut c_double,
    force_noise_rms: *mut c_double,
    _box: *const c_double,
    user_data: *mut c_void,
) {
    unsafe {
        if !user_data.is_null() {
            *(user_data as *mut i32) += 1;
        }
        if n_atoms < 2 {
            *energy = 0.0;
            return;
        }
        let pos = std::slice::from_raw_parts(r, (3 * n_atoms) as usize);
        let fout = std::slice::from_raw_parts_mut(f, (3 * n_atoms) as usize);
        let dx = pos[3] - pos[0];
        let dy = pos[4] - pos[1];
        let dz = pos[5] - pos[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        let ex = (-1.5 * (dist - 2.5)).exp();
        let one_minus = 1.0 - ex;
        *energy = 0.5 * one_minus * one_minus - 0.5;
        let de_dr = 2.0 * 0.5 * 1.5 * one_minus * ex;
        let inv_r = if dist > 0.0 { 1.0 / dist } else { 0.0 };
        fout[0] = de_dr * dx * inv_r;
        fout[1] = de_dr * dy * inv_r;
        fout[2] = de_dr * dz * inv_r;
        fout[3] = -fout[0];
        fout[4] = -fout[1];
        fout[5] = -fout[2];
        if !energy_noise_rms.is_null() {
            *energy_noise_rms = 1e-4;
        }
        if !force_noise_rms.is_null() {
            *force_noise_rms = 2e-4;
        }
    }
}

extern "C" fn flat_morse_plateau_force(
    n_atoms: c_long,
    _r: *const c_double,
    _atomic_nrs: *const c_int,
    f: *mut c_double,
    energy: *mut c_double,
    energy_noise_rms: *mut c_double,
    _box: *const c_double,
    _user_data: *mut c_void,
) {
    unsafe {
        *energy = 0.0;
        let fout = std::slice::from_raw_parts_mut(f, (3 * n_atoms) as usize);
        fout.fill(0.0);
        if !energy_noise_rms.is_null() {
            *energy_noise_rms = 0.0;
        }
    }
}

#[test]
fn use_hssvd_backend_reaches_the_c_api_as_a_gpr_hssvd_backend_t() {
    let default = gpr::gpr_hssvd_backend_t_GPR_HSSVD_BACKEND_DEFAULT as i32;
    let hssvd = gpr::gpr_hssvd_backend_t_GPR_HSSVD_BACKEND_HSSVD as i32;
    let cholesky = gpr::gpr_hssvd_backend_t_GPR_HSSVD_BACKEND_CHOLESKY as i32;
    let selection = |model: &safe::Model| {
        let mut out = -1i32;
        let status = unsafe { gpr::gpr_model_get_hssvd_backend(model.as_ptr(), &mut out) };
        assert_eq!(status, gpr::GPR_SUCCESS as i32);
        out
    };

    let atoms = safe::Atoms::simple(2).expect("atoms");
    let mut model = safe::Model::create(gpr::gpr_model_type_t_GPR_MODEL_GP).expect("model");
    let mut cfg = safe::model_config_defaults();
    assert_eq!(cfg.use_hssvd_backend, hssvd);
    cfg.max_iter = 25;
    cfg.use_hssvd_backend = cholesky;
    model
        .init(&cfg, &atoms)
        .expect("init with the Cholesky solver");
    assert_eq!(selection(&model), cholesky);
    assert!(!model.hssvd_backend().expect("hssvd_backend"));

    let n_obs = 5;
    let n_coords = 6;
    let mut r = vec![0.0f64; n_obs * n_coords];
    let mut e = vec![0.0f64; n_obs];
    let mut g = vec![0.0f64; n_obs * n_coords];
    for i in 0..n_obs {
        let x = [
            0.0,
            0.0,
            0.0,
            1.0 + 0.12 * (i as f64),
            0.04 * (i as f64),
            0.0,
        ];
        let (ei, gi) = safe::potential_lj(&x, 2, 1.0, 1.0).expect("lj");
        r[i * n_coords..(i + 1) * n_coords].copy_from_slice(&x);
        e[i] = ei;
        g[i * n_coords..(i + 1) * n_coords].copy_from_slice(&gi);
    }
    model
        .train(&r, &e, &g, n_obs as i32, n_coords as i32)
        .expect("train");
    assert_eq!(selection(&model), cholesky);
    let q0 = [0.0, 0.0, 0.0, 1.2, 0.02, 0.0];
    assert!(model.predict(&q0).expect("cholesky predict").0.is_finite());

    for invalid in [-1, 3, 7] {
        let mut bad = cfg;
        bad.use_hssvd_backend = invalid;
        let err = model
            .init(&bad, &atoms)
            .expect_err("init refuses the value");
        assert_eq!(err.status, gpr::GPR_ERR_INVALID_ARG as i32, "{invalid}");
        assert!(err.message.contains("use_hssvd_backend"), "{}", err.message);
        assert_eq!(model.n_observations(), n_obs as i32);
        let status = unsafe { gpr::gpr_model_set_hssvd_backend(model.as_ptr(), invalid) };
        assert_eq!(status, gpr::GPR_ERR_INVALID_ARG as i32, "{invalid}");
        assert_eq!(selection(&model), cholesky);
    }

    cfg.use_hssvd_backend = default;
    model
        .init(&cfg, &atoms)
        .expect("init with the library default");
    assert_eq!(selection(&model), default);
    assert!(model.hssvd_backend().expect("hssvd_backend"));
    model.set_hssvd_backend(false).expect("set_hssvd_backend");
    assert_eq!(selection(&model), cholesky);
    model.set_hssvd_backend(true).expect("set_hssvd_backend");
    assert_eq!(selection(&model), hssvd);
}

#[test]
fn abi_1_12_model_hvp_support_rff_and_conditioning() {
    safe::abi_check().expect("abi_check");
    let (maj, min) = safe::abi_version();
    assert_eq!(maj, gpr::GPR_C_ABI_MAJOR as i32);
    assert!(min >= gpr::GPR_C_ABI_MINOR as i32);
    assert!(safe::omp_max_threads() >= 1);

    let atoms = safe::Atoms::simple(2).expect("atoms");
    assert_eq!(atoms.n_moving(), 2);
    assert_eq!(atoms.n_pairtypes(), 1);

    let mut model = safe::Model::create(gpr::gpr_model_type_t_GPR_MODEL_GP).expect("model");
    let mut cfg = safe::model_config_defaults();
    cfg.max_iter = 25;
    cfg.report_level = 0;
    model.init(&cfg, &atoms).expect("init");
    assert!(model.hssvd_backend().expect("default HS-SVD backend"));
    model.set_hssvd_backend(false).expect("disable HS-SVD backend");
    assert!(!model.hssvd_backend().expect("disabled HS-SVD backend"));
    model.set_hssvd_backend(true).expect("enable HS-SVD backend");

    let q0 = [0.0, 0.0, 0.0, 1.2, 0.02, 0.0];
    assert!(!model.prediction_supported(&q0).expect("untrained support"));

    let n_obs = 5;
    let n_coords = 6;
    let mut r = vec![0.0f64; n_obs * n_coords];
    let mut e = vec![0.0f64; n_obs];
    let mut g = vec![0.0f64; n_obs * n_coords];
    for i in 0..n_obs {
        let mut x = [0.0f64; 6];
        x[3] = 1.0 + 0.12 * (i as f64);
        x[4] = 0.04 * (i as f64);
        let (ei, gi) = safe::potential_lj(&x, 2, 1.0, 1.0).expect("lj");
        r[i * n_coords..(i + 1) * n_coords].copy_from_slice(&x);
        e[i] = ei;
        g[i * n_coords..(i + 1) * n_coords].copy_from_slice(&gi);
    }

    safe::set_library_serial(true).expect("serial on");
    safe::train_phase_reset();
    model
        .train(&r, &e, &g, n_obs as i32, n_coords as i32)
        .expect("train");
    safe::set_library_serial(false).expect("serial off");

    assert_eq!(model.n_observations(), n_obs as i32);
    // MAP pin by stop reason: rgmin "library" 18, builtin SCG "tolerances" 14.
    let pins = fit_pins(&model.fit_stop_reason());
    assert_eq!(model.fit_iterations(), pins.map);

    let leaves = safe::train_phase_read_leaves();
    assert!(leaves.condition_s >= 0.0);

    assert!(model
        .prediction_supported(&q0)
        .expect("supported near data"));
    let q_far = [0.0, 0.0, 0.0, 20.0, 0.0, 0.0];
    assert!(!model.prediction_supported(&q_far).expect("unsupported far"));

    let h = model.predict_hessian(&q0).expect("hessian");
    let v = [0.1, -0.2, 0.3, 0.7, -0.4, 0.2];
    let hv = model.predict_hessian_action(&q0, &v).expect("hvp");
    for i in 0..n_coords {
        let mut dot = 0.0;
        for j in 0..n_coords {
            dot += h[i * n_coords + j] * v[j];
        }
        assert!((dot - hv[i]).abs() < 1e-8);
    }

    let cap = (n_obs * (1 + n_coords)) as i32;
    let (pf_e, _scale, _mean, kstar, weights) = model
        .prediction_factors(&q0, cap)
        .expect("prediction_factors");
    assert!(pf_e.is_finite());
    assert!(!kstar.is_empty());
    assert_eq!(kstar.len(), weights.len());

    let (interval_lo, interval_hi) = model
        .predict_energy_variance_interval(&q0, n_coords as i32)
        .expect("energy variance interval");
    assert_eq!(interval_lo.len(), 1);
    assert!(interval_lo[0] <= interval_hi[0]);
    let noise = model.noise_floor_report().expect("noise_floor_report");
    assert!(noise.sigma2_floored >= noise.sigma2_requested);
    assert!(noise.sigma2_interval >= noise.sigma2_floored);

    model.set_rff_features(0, 0.0).expect("set_rff");
    let rff = model.rff_selection().expect("rff_selection");
    assert_eq!(rff.automatic, 0);

    assert!(!model.rigid_null_deflation().expect("rigid_null_deflation"));
    model
        .set_rigid_null_deflation(true)
        .expect("set_rigid_null_deflation(true)");
    assert!(model.rigid_null_deflation().expect("rigid_null_deflation"));
    model
        .set_rigid_null_deflation(false)
        .expect("set_rigid_null_deflation(false)");
    assert!(!model.rigid_null_deflation().expect("rigid_null_deflation"));

    model.set_sigma2(1e-4).expect("set_sigma2");
    assert!((model.sigma2().expect("sigma2") - 1e-4).abs() < 1e-12);

    let (ml, lengthscales) = model
        .train_marginal_likelihood(&r, &e, &g, n_obs as i32, n_coords as i32)
        .expect("train_marginal_likelihood");
    assert!(ml.n_lengthscales > 0);
    // Marginal-likelihood pin: rgmin "library" 28, builtin SCG "tolerances" 18.
    assert_eq!(ml.optimizer_iterations, pins.marginal_likelihood);
    assert_eq!(model.fit_iterations(), pins.marginal_likelihood);
    assert_eq!(model.fit_restarts().expect("fit_restarts"), 0);
    assert_eq!(lengthscales.len(), ml.n_lengthscales as usize);
    // Fifteen iterations stop the first start short of convergence.
    let mut restart_cfg = safe::model_config_defaults();
    restart_cfg.max_iter = 15;
    restart_cfg.report_level = 0;
    let mut restart_model =
        safe::Model::create(gpr::gpr_model_type_t_GPR_MODEL_GP).expect("model");
    restart_model.init(&restart_cfg, &atoms).expect("restart init");
    let (ml_restart, _) = restart_model
        .train_marginal_likelihood(&r, &e, &g, n_obs as i32, n_coords as i32)
        .expect("restart train_marginal_likelihood");
    assert_eq!(restart_model.fit_restarts().expect("fit_restarts"), 1);
    assert_eq!(ml_restart.optimizer_iterations, restart_model.fit_iterations());
    let held_out = model
        .calibrate_forces(&r[..n_coords], &g[..n_coords], 1, n_coords as i32, 0.8)
        .expect("calibrate_forces");
    assert!(held_out.components > 0);
    let loo = model.calibrate_loo(0.8).expect("calibrate_loo");
    assert!(loo.components > 0);
    model
        .append_fixed(&r[..n_coords], &e[..1], &g[..n_coords], 1, n_coords as i32)
        .expect("append_fixed");
    assert_eq!(model.n_observations(), n_obs as i32 + 1);
}

#[test]
fn potential_with_uncertainty_uncertified_stop_and_minimize() {
    let mut calls: i32 = 0;
    let pot = unsafe {
        safe::Potential::from_force_with_uncertainty_raw(
            Some(morse_force_with_uncertainty),
            (&mut calls as *mut i32) as *mut c_void,
        )
    }
    .expect("from_force_with_uncertainty");
    let r = [0.0, 0.0, 0.0, 2.7, 0.0, 0.0];
    let z = [29, 29];
    let mut f = [0.0f64; 6];
    let (_e, en_rms, fn_rms) = pot
        .force_with_uncertainty(2, &r, &z, &mut f, None)
        .expect("force_with_uncertainty");
    assert_eq!(calls, 1);
    assert!((en_rms - 1e-4).abs() < 1e-12);
    assert!((fn_rms - 2e-4).abs() < 1e-12);

    let plateau =
        unsafe { safe::Potential::from_force_raw(Some(flat_morse_plateau_force), ptr::null_mut()) }
            .expect("plateau");
    let atoms = safe::Atoms::simple(2).expect("atoms");
    let mut dcfg = safe::dimer_config_defaults();
    dcfg.report_level = 0;
    dcfg.T_dimer = 0.1;
    let orient = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let mut report = safe::dimer_report_default();
    report.max_oracle_calls = 50;
    safe::dimer_search_report(&plateau, &atoms, &r, &orient, &dcfg, &mut report)
        .expect("dimer_search_report");
    assert_eq!(report.converged, 0);
    assert_eq!(
        report.stop,
        gpr::gpr_dimer_stop_t_GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP
    );
    assert_eq!(report.certified, 0);
    assert!(report.n_certificate_calls > 0);

    // Minimizer on LJ via gpr_oracle_lj
    let mut lj_params = gpr::gpr_lj_params_t {
        n_atoms: 2,
        epsilon: 1.0,
        sigma: 1.0,
    };
    let mut mcfg = safe::minimize_config_defaults();
    mcfg.verbose = 0;
    mcfg.conv_tol = 1e-2;
    mcfg.max_oracle_calls = 30;
    let r0 = [0.0, 0.0, 0.0, 1.35, 0.0, 0.0];
    let (_rf, _ef, _gf, _conv, n_calls) = unsafe {
        safe::minimize_raw(
            Some(gpr::gpr_oracle_lj),
            (&mut lj_params as *mut gpr::gpr_lj_params_t) as *mut c_void,
            &r0,
            &atoms,
            &mcfg,
        )
    }
    .expect("minimize");
    assert!(n_calls > 0 && n_calls <= 30);
}

#[test]
fn safe_wrappers_reject_undersized_and_negative_dims() {
    let atoms = safe::Atoms::simple(2).expect("atoms");
    let mut model = safe::Model::create(gpr::gpr_model_type_t_GPR_MODEL_GP).expect("model");
    let mut cfg = safe::model_config_defaults();
    cfg.max_iter = 10;
    cfg.report_level = 0;
    model.init(&cfg, &atoms).expect("init");

    let n_obs = 3;
    let n_coords = 6;
    let mut r = vec![0.0f64; n_obs * n_coords];
    let mut e = vec![0.0f64; n_obs];
    let mut g = vec![0.0f64; n_obs * n_coords];
    for i in 0..n_obs {
        let mut x = [0.0f64; 6];
        x[3] = 1.0 + 0.15 * (i as f64);
        let (ei, gi) = safe::potential_lj(&x, 2, 1.0, 1.0).expect("lj");
        r[i * n_coords..(i + 1) * n_coords].copy_from_slice(&x);
        e[i] = ei;
        g[i * n_coords..(i + 1) * n_coords].copy_from_slice(&gi);
    }
    model
        .train(&r, &e, &g, n_obs as i32, n_coords as i32)
        .expect("train");

    // Undersized batch query must fail before calling unchecked C.
    let short_queries = vec![0.0f64; 5];
    let err = model
        .predict_batch_unchecked(&short_queries, 2, 6)
        .expect_err("undersized predict_batch_unchecked must error");
    assert_eq!(err.status, gpr::GPR_ERR_INVALID_ARG);

    // Negative / overflowing dimensions must return GPR_ERR_INVALID_ARG without panic/wrap.
    let err = model
        .train_unchecked(&r, &e, &g, -1, 6)
        .expect_err("negative n_obs must error");
    assert_eq!(err.status, gpr::GPR_ERR_INVALID_ARG);
    let err = model
        .train_unchecked(&r, &e, &g, i32::MAX, i32::MAX)
        .expect_err("overflowing train dims must error");
    assert_eq!(err.status, gpr::GPR_ERR_INVALID_ARG);
    let err = model
        .update_unchecked(&r, &e, &g, -1, 6)
        .expect_err("negative n_new must error");
    assert_eq!(err.status, gpr::GPR_ERR_INVALID_ARG);
    let err = model
        .predict_batch_unchecked(&r, -1, 6)
        .expect_err("negative n_queries must error");
    assert_eq!(err.status, gpr::GPR_ERR_INVALID_ARG);

    let pot =
        unsafe { safe::Potential::from_force_raw(Some(flat_morse_plateau_force), ptr::null_mut()) }
            .expect("plateau");
    let mut f = [0.0f64; 6];
    let z = [29, 29];
    let err = pot
        .force(-1, &r[..6], &z, &mut f, None)
        .expect_err("negative n_atoms in force must error");
    assert_eq!(err.status, gpr::GPR_ERR_INVALID_ARG);

    let pot_u = unsafe {
        safe::Potential::from_force_with_uncertainty_raw(
            Some(morse_force_with_uncertainty),
            ptr::null_mut(),
        )
    }
    .expect("morse_u");
    let err = pot_u
        .force_with_uncertainty(-1, &r[..6], &z, &mut f, None)
        .expect_err("negative n_atoms in force_with_uncertainty must error");
    assert_eq!(err.status, gpr::GPR_ERR_INVALID_ARG);
}
