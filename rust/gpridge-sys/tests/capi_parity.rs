use std::os::raw::{c_double, c_int, c_long, c_void};
use std::ptr;

use gpridge_sys as gpr;
use gpridge_sys::safe;

/// Optimizer iterations of the five-row Lennard-Jones fit at max_iter = 25:
/// the MAP fit, and the marginal-likelihood fit that follows it. The count
/// is the SCG steps plus the L-BFGS fallback. This fit stops with "library".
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

pub(crate) fn use_hssvd_backend_reaches_the_c_api_as_a_gpr_hssvd_backend_t() {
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

pub(crate) fn abi_1_12_model_hvp_support_rff_and_conditioning() {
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
    model
        .set_hssvd_backend(false)
        .expect("disable HS-SVD backend");
    assert!(!model.hssvd_backend().expect("disabled HS-SVD backend"));
    model
        .set_hssvd_backend(true)
        .expect("enable HS-SVD backend");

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

    safe::set_linalg_threads(1).expect("one worker");
    safe::train_phase_reset();
    model
        .train(&r, &e, &g, n_obs as i32, n_coords as i32)
        .expect("train");
    safe::set_linalg_threads(2).expect("two workers");

    assert_eq!(model.n_observations(), n_obs as i32);
    // MAP pin for stop reason "library": 18.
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
    let mut v_long = v.to_vec();
    v_long.push(1.0e6);
    match model.predict_hessian_action(&q0, &v_long) {
        Err(err) => assert_eq!(err.status, gpr::GPR_ERR_INVALID_ARG),
        Ok(_) => panic!("a longer direction must not be truncated to the query"),
    }
    assert!(model.predict_hessian_action(&q0, &v[..3]).is_err());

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
    if matches!(safe::backend_name().as_str(), "scalapack" | "slate") {
        let err = model
            .set_rigid_null_deflation(true)
            .expect_err("ScaLAPACK/SLATE builds reject rigid_null_deflation(true)");
        assert_eq!(err.status, gpr::GPR_ERR_UNSUPPORTED);
        assert!(!model.rigid_null_deflation().expect("rigid_null_deflation"));
    } else {
        model
            .set_rigid_null_deflation(true)
            .expect("set_rigid_null_deflation(true)");
        assert!(model.rigid_null_deflation().expect("rigid_null_deflation"));
    }
    model
        .set_rigid_null_deflation(false)
        .expect("set_rigid_null_deflation(false)");
    assert!(!model.rigid_null_deflation().expect("rigid_null_deflation"));

    assert_eq!(model.fit_rows().expect("fit_rows"), 5);
    model.set_fit_rows(0).expect("set_fit_rows(0)");
    assert!(model.set_fit_rows(-1).is_err());
    assert_eq!(model.fit_rows().expect("fit_rows"), 0);
    model.set_fit_rows(5).expect("set_fit_rows(5)");
    assert_eq!(model.fit_rows().expect("fit_rows"), 5);

    model.set_sigma2(1e-4).expect("set_sigma2");
    assert!((model.sigma2().expect("sigma2") - 1e-4).abs() < 1e-12);

    let (ml, lengthscales) = model
        .train_marginal_likelihood(&r, &e, &g, n_obs as i32, n_coords as i32)
        .expect("train_marginal_likelihood");
    assert!(ml.n_lengthscales > 0);
    // Marginal-likelihood pin for stop reason "library": 28 (+/- 3 across BLAS).
    assert!(
        (ml.optimizer_iterations - pins.marginal_likelihood).abs() <= 3,
        "ml optimizer_iterations {} outside {} +/- 3",
        ml.optimizer_iterations,
        pins.marginal_likelihood,
    );
    assert_eq!(model.fit_iterations(), ml.optimizer_iterations);
    assert_eq!(model.fit_restarts().expect("fit_restarts"), 0);
    assert_eq!(lengthscales.len(), ml.n_lengthscales as usize);
    // Fifteen iterations stop the first start short of convergence.
    let mut restart_cfg = safe::model_config_defaults();
    restart_cfg.max_iter = 15;
    restart_cfg.report_level = 0;
    let mut restart_model = safe::Model::create(gpr::gpr_model_type_t_GPR_MODEL_GP).expect("model");
    restart_model
        .init(&restart_cfg, &atoms)
        .expect("restart init");
    let (ml_restart, _) = restart_model
        .train_marginal_likelihood(&r, &e, &g, n_obs as i32, n_coords as i32)
        .expect("restart train_marginal_likelihood");
    assert_eq!(restart_model.fit_restarts().expect("fit_restarts"), 1);
    assert_eq!(
        ml_restart.optimizer_iterations,
        restart_model.fit_iterations()
    );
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

pub(crate) fn potential_with_uncertainty_uncertified_stop_and_minimize() {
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

pub(crate) fn safe_wrappers_reject_undersized_and_negative_dims() {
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

#[cfg(feature = "runtime")]
pub(crate) fn residual_session_embedding_invariance_training_gradients_and_validation() {
    use gpridge_sys::session::{GprCurvatureEngineSession, GprEngineError, HillPolicy};
    use std::path::PathBuf;

    let require_engine = std::env::var_os("GPRIDGE_REQUIRE_ENGINE").is_some();
    let lib_path = if let Some(explicit) = std::env::var_os("GPR_ENGINE_LIBRARY") {
        let p = PathBuf::from(explicit);
        assert!(
            p.is_file(),
            "GPR_ENGINE_LIBRARY was set but does not point to an existing file: {}",
            p.display()
        );
        p
    } else if let Some(dir) =
        std::env::var_os("GPRIDGE_LIBDIR").or_else(|| std::env::var_os("GPRIDGE_LIB_DIR"))
    {
        let p = PathBuf::from(&dir).join(if cfg!(target_os = "macos") {
            "libgpr_engine.dylib"
        } else {
            "libgpr_engine.so"
        });
        assert!(
            p.is_file(),
            "GPRIDGE_LIBDIR was set ({}) but engine library was not found at {}",
            PathBuf::from(dir).display(),
            p.display()
        );
        p
    } else if require_engine {
        panic!("GPRIDGE_REQUIRE_ENGINE is set, but neither GPR_ENGINE_LIBRARY nor GPRIDGE_LIBDIR was provided");
    } else {
        return;
    };

    // 1. Reject non-finite inputs at open and learn_points.
    let err_nan = GprCurvatureEngineSession::open(
        &lib_path,
        &[f64::NAN],
        0.0,
        &[-2.0],
        HillPolicy::Gp,
        |_| {},
    );
    assert!(matches!(err_nan, Err(GprEngineError::Value(_))));

    let mut sess_val =
        GprCurvatureEngineSession::open(&lib_path, &[0.0], 0.0, &[-2.0], HillPolicy::Gp, |_| {})
            .expect("open valid 1D session");
    assert!(matches!(
        sess_val.learn_points(&[f64::INFINITY], 1, &[0.0], &[0.0]),
        Err(GprEngineError::Value(_))
    ));
    assert!(matches!(
        sess_val.hessian(&[f64::NAN]),
        Err(GprEngineError::Value(_))
    ));

    // 2. 1D training gradient reproduction (frozen anchors do not dilute gradients).
    let mut sess_1d =
        GprCurvatureEngineSession::open(&lib_path, &[0.0], 0.0, &[-2.0], HillPolicy::Gp, |cfg| {
            cfg.sigma2 = 1.0e-8;
            cfg.jitter_sigma2 = 1.0e-5;
        })
        .expect("open 1D session");
    let pts_1d = [-0.2_f64, -0.1, 0.0, 0.1, 0.2];
    for &x in &pts_1d {
        let e = -x * x + 0.5 * x.powi(3);
        let g = -2.0 * x + 1.5 * x.powi(2);
        sess_1d.learn_points(&[x], 1, &[e], &[g]).expect("learn 1D");
    }
    let (e_pred_1d, g_pred_1d) = sess_1d.predict(&pts_1d, pts_1d.len()).expect("predict 1D");
    for (i, &x) in pts_1d.iter().enumerate() {
        let e_true = -x * x + 0.5 * x.powi(3);
        let g_true = -2.0 * x + 1.5 * x.powi(2);
        assert!(
            (e_pred_1d[i] - e_true).abs() < 5.0e-4,
            "1D energy mismatch at {x}: got {}, expected {e_true}",
            e_pred_1d[i]
        );
        assert!(
            (g_pred_1d[i] - g_true).abs() < 5.0e-3,
            "1D gradient mismatch at {x}: got {}, expected {g_true}",
            g_pred_1d[i]
        );
    }

    // 3. 2D origin invariance and energy-unit scale invariance.
    let run_2d = |s: f64, origin: [f64; 2]| -> (f64, Vec<f64>, Vec<f64>) {
        let x_ts = [origin[0], origin[1]];
        let h_ts = [-2.0 * s, 0.0, 0.0, 4.0 * s];
        let mut sess =
            GprCurvatureEngineSession::open(&lib_path, &x_ts, 0.0, &h_ts, HillPolicy::Gp, |cfg| {
                cfg.sigma2 = 1.0e-8;
                cfg.jitter_sigma2 = 1.0e-5;
            })
            .expect("open 2D");
        let pts = [
            [0.0, 0.0],
            [0.2, 0.0],
            [-0.2, 0.0],
            [0.0, 0.2],
            [0.0, -0.2],
            [0.1, 0.1],
            [0.1, -0.1],
            [-0.1, 0.1],
            [-0.1, -0.1],
        ];
        for [dx, dy] in pts {
            let x = [origin[0] + dx, origin[1] + dy];
            let e = s * (-dx * dx + 2.0 * dy * dy + 0.5 * (dx.powi(3) + dy.powi(3)));
            let g = [
                s * (-2.0 * dx + 1.5 * dx * dx),
                s * (4.0 * dy + 1.5 * dy * dy),
            ];
            sess.learn_points(&x, 1, &[e], &g).expect("learn 2D");
        }
        let q = [origin[0] + 0.05, origin[1] + 0.12];
        let (e_p, g_p) = sess.predict(&q, 1).expect("predict 2D");
        let h_p = sess
            .hessian(&[origin[0], origin[1] + 0.1])
            .expect("hessian 2D");
        (
            e_p[0] / s,
            g_p.into_iter().map(|v| v / s).collect(),
            h_p.into_iter().map(|v| v / s).collect(),
        )
    };
    let (e_base, g_base, h_base) = run_2d(1.0, [0.0, 0.0]);
    let (e_shift, g_shift, h_shift) = run_2d(1.0, [100.0, -50.0]);
    let (e_scale, g_scale, h_scale) = run_2d(1000.0, [0.0, 0.0]);
    assert!(
        (e_base - e_shift).abs() < 1.0e-12,
        "origin shift energy diff"
    );
    for k in 0..2 {
        assert!(
            (g_base[k] - g_shift[k]).abs() < 1.0e-12,
            "origin shift grad diff"
        );
    }
    for k in 0..4 {
        assert!(
            (h_base[k] - h_shift[k]).abs() < 1.0e-11,
            "origin shift hess diff"
        );
    }
    assert!(
        (e_base - e_scale).abs() < 2.0e-3,
        "unit scale energy diff: base={e_base} scale={e_scale}"
    );
    for k in 0..2 {
        assert!(
            (g_base[k] - g_scale[k]).abs() < 2.0e-2,
            "unit scale grad diff: base={} scale={}",
            g_base[k],
            g_scale[k]
        );
    }
    assert!(
        (h_base[3] - 4.3).abs() < 0.1 && (h_scale[3] - 4.3).abs() < 0.1,
        "unit scale hess: base={} scale={}",
        h_base[3],
        h_scale[3]
    );

    // 4. 3D out-of-plane mirror asymmetry (4 non-coplanar anchors distinguish +z and -z).
    let mut sess_3d = GprCurvatureEngineSession::open(
        &lib_path,
        &[0.0, 0.0, 0.0],
        0.0,
        &[-2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 6.0],
        HillPolicy::Gp,
        |cfg| {
            cfg.sigma2 = 1.0e-8;
            cfg.jitter_sigma2 = 1.0e-5;
        },
    )
    .expect("open 3D");
    let pts_3d: [[f64; 3]; 7] = [
        [0.0, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [-0.2, 0.0, 0.0],
        [0.0, 0.2, 0.0],
        [0.0, -0.2, 0.0],
        [0.0, 0.0, 0.2],
        [0.0, 0.0, -0.2],
    ];
    for [x, y, z] in pts_3d {
        let e = -x * x + 2.0 * y * y + 3.0 * z * z + 0.5 * (x.powi(3) + y.powi(3) + z.powi(3));
        let g = [
            -2.0 * x + 1.5 * x * x,
            4.0 * y + 1.5 * y * y,
            6.0 * z + 1.5 * z * z,
        ];
        sess_3d
            .learn_points(&[x, y, z], 1, &[e], &g)
            .expect("learn 3D");
    }
    let (ep_z, gp_z) = sess_3d.predict(&[0.0, 0.0, 0.2], 1).expect("pred +z");
    let (en_z, gn_z) = sess_3d.predict(&[0.0, 0.0, -0.2], 1).expect("pred -z");
    assert!((ep_z[0] - 0.124).abs() < 1.0e-3);
    assert!((en_z[0] - 0.116).abs() < 1.0e-3);
    assert!((gp_z[2] - 1.26).abs() < 5.0e-3);
    assert!((gn_z[2] - (-1.14)).abs() < 5.0e-3);
}
