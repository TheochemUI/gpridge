use std::ffi::CStr;

pub(crate) fn version_matches_the_loaded_library() {
    unsafe {
        let version = CStr::from_ptr(gpridge_sys::gpr_version());
        let text = version.to_str().expect("version is utf-8");
        assert_eq!(text, env!("CARGO_PKG_VERSION"), "unexpected gpr_version()");
        let status = gpridge_sys::gpr_abi_check(
            gpridge_sys::GPR_C_ABI_MAJOR as i32,
            gpridge_sys::GPR_C_ABI_MINOR as i32,
        );
        assert_eq!(status, 0, "gpr_abi_check failed: {status}");
    }
}

#[cfg(feature = "runtime")]
pub(crate) fn curvature_session_matches_dense_hessian_and_reports_counts() {
    use gpridge_sys::session::{GprCurvatureEngineSession, GprEngineError, GprPhase, HillPolicy};
    use std::path::Path;

    let libdir = std::env::var("GPRIDGE_LIBDIR").expect(
        "GPRIDGE_LIBDIR must point to the directory containing built libgpridge and libgpr_engine",
    );
    let suffix = if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    };
    let lib_path = Path::new(&libdir).join(format!("libgpridge.{suffix}"));
    assert!(
        lib_path.is_file(),
        "GPRIDGE_LIBDIR does not contain {}: {}",
        lib_path.display(),
        libdir
    );

    let d = 6;
    let x_ts = vec![0.0, 0.0, 0.0, 1.2, 0.02, 0.0];
    let mut h_ts = vec![0.0; d * d];
    for i in 0..d {
        h_ts[i * d + i] = (i + 1) as f64;
    }
    let v = vec![0.3, -0.7, 0.2, 0.5, 1.1, -0.4];

    let mut session =
        GprCurvatureEngineSession::open(&lib_path, &x_ts, 0.0, &h_ts, HillPolicy::Gp, |_| {})
            .expect("open session");

    let untrained = session.hessian_action(&x_ts, &v).expect("untrained action");
    let mut expected_saddle = vec![0.0; d];
    for r in 0..d {
        for c in 0..d {
            expected_saddle[r] += h_ts[r * d + c] * v[c];
        }
    }
    let bar0 = untrained.ops as f64 * f64::EPSILON * untrained.scale;
    for (got, want) in untrained.value.iter().zip(&expected_saddle) {
        assert!((got - want).abs() <= bar0);
    }

    let mut xs = Vec::new();
    let mut es = Vec::new();
    let mut gs = Vec::new();
    for i in 0..4 {
        let bond = 1.0 + 0.15 * f64::from(i);
        let lat = 0.05 * f64::from(i);
        let x = [0.0, 0.0, 0.0, bond, lat, 0.0];
        let mut e = 0.0;
        let mut g = [0.0; 6];
        let rc = unsafe {
            gpridge_sys::gpr_potential_lj(x.as_ptr(), 2, 1.0, 1.0, &mut e, g.as_mut_ptr())
        };
        assert_eq!(rc, 0);
        xs.extend_from_slice(&x);
        es.push(e);
        gs.extend_from_slice(&g);
    }
    session
        .learn_points(&xs, es.len(), &es, &gs)
        .expect("learn points");

    let trained = session.hessian_action(&x_ts, &v).expect("trained action");
    let hess = session.hessian(&x_ts).expect("dense hessian");
    let mut expected = vec![0.0; d];
    for r in 0..d {
        for c in 0..d {
            expected[r] += hess[r * d + c] * v[c];
        }
    }
    let bar1 = trained.ops as f64 * f64::EPSILON * trained.scale;
    for (got, want) in trained.value.iter().zip(&expected) {
        assert!((got - want).abs() <= bar1);
    }

    let outside = vec![0.0; d];
    let err = session
        .hessian_action(&outside, &v)
        .expect_err("outside kernel support");
    assert_eq!(err, GprEngineError::OutsidePredictionSupport(outside));

    session.set_phase(GprPhase::Surrogate).expect("set phase");
    let (pred_e, pred_g) = session.predict(&x_ts, 1).expect("predict");
    assert_eq!(pred_e.len(), 1);
    assert_eq!(pred_g.len(), d);

    let stats = session.stats().expect("stats");
    assert_eq!(stats.observations, 4);
    assert_eq!(stats.fits, 1);
    assert_eq!(stats.gp_hessians, 2);
    assert_eq!(stats.gp_predictions, 1);

    // 1D non-Cartesian coordinate system and multi-species atomic_numbers.
    let x_1d = vec![0.0];
    let h_1d = vec![-2.0];
    let mut session_1d =
        GprCurvatureEngineSession::open(&lib_path, &x_1d, 0.0, &h_1d, HillPolicy::Gp, |_| {})
            .expect("open 1D session");
    session_1d
        .learn_points(
            &[-0.2, 0.0, 0.2],
            3,
            &[-0.04, 0.0, -0.04],
            &[0.4, 0.0, -0.4],
        )
        .expect("learn 1D points");
    let act_1d = session_1d
        .hessian_action(&[0.05], &[1.0])
        .expect("1D hessian action");
    let hess_1d = session_1d.hessian(&[0.05]).expect("1D dense hessian");
    let bar_1d = act_1d.ops as f64 * f64::EPSILON * act_1d.scale;
    assert!((act_1d.value[0] - hess_1d[0]).abs() <= bar_1d);

    let mut session_hetero = GprCurvatureEngineSession::open_with_atomic_numbers(
        &lib_path,
        &x_ts,
        0.0,
        &h_ts,
        Some(&[1, 8]),
        HillPolicy::Gp,
        |_| {},
    )
    .expect("open heterogeneous session");
    session_hetero
        .learn_points(&xs, es.len(), &es, &gs)
        .expect("learn heterogeneous points");
    let act_hetero = session_hetero
        .hessian_action(&x_ts, &v)
        .expect("heterogeneous hessian action");
    let hess_hetero = session_hetero
        .hessian(&x_ts)
        .expect("heterogeneous dense hessian");
    let mut expected_hetero = vec![0.0; d];
    for r in 0..d {
        for c in 0..d {
            expected_hetero[r] += hess_hetero[r * d + c] * v[c];
        }
    }
    let bar_hetero = act_hetero.ops as f64 * f64::EPSILON * act_hetero.scale;
    for (got, want) in act_hetero.value.iter().zip(&expected_hetero) {
        assert!((got - want).abs() <= bar_hetero);
    }

    // Batch-order insensitivity (staged vs all-at-once) and hyperparameter validation.
    let nan_err =
        GprCurvatureEngineSession::open(&lib_path, &x_1d, 0.0, &h_1d, HillPolicy::Gp, |cfg| {
            cfg.sigma2 = f64::NAN;
        })
        .err()
        .expect("NaN sigma2 must be rejected");
    assert!(
        matches!(nan_err, GprEngineError::Value(_)),
        "expected GprEngineError::Value, got {nan_err:?}"
    );

    let pts_1d: [f64; 5] = [-0.2, 0.0, 0.2, 1.5, -1.5];
    let es_1d: Vec<f64> = pts_1d.iter().map(|&x| -x * x + 0.25 * x.powi(4)).collect();
    let gs_1d: Vec<f64> = pts_1d.iter().map(|&x| -2.0 * x + x.powi(3)).collect();

    let mut batch_session =
        GprCurvatureEngineSession::open(&lib_path, &x_1d, 0.0, &h_1d, HillPolicy::Gp, |_| {})
            .expect("open batch session");
    batch_session
        .learn_points(&pts_1d, pts_1d.len(), &es_1d, &gs_1d)
        .expect("learn all at once");
    batch_session
        .set_phase(GprPhase::Surrogate)
        .expect("batch surrogate phase");
    let (e_batch, g_batch) = batch_session.predict(&[0.3], 1).expect("batch predict");
    let h_batch = batch_session.hessian(&[0.3]).expect("batch hessian");

    let mut staged_session =
        GprCurvatureEngineSession::open(&lib_path, &x_1d, 0.0, &h_1d, HillPolicy::Gp, |_| {})
            .expect("open staged session");
    staged_session
        .learn_points(&pts_1d[..3], 3, &es_1d[..3], &gs_1d[..3])
        .expect("learn stage 1");
    staged_session
        .set_phase(GprPhase::Surrogate)
        .expect("staged surrogate phase");
    let _ = staged_session
        .predict(&[0.05], 1)
        .expect("intermediate fit on narrower subset");
    staged_session
        .learn_points(&pts_1d[3..], 2, &es_1d[3..], &gs_1d[3..])
        .expect("learn stage 2");
    let (e_staged, g_staged) = staged_session.predict(&[0.3], 1).expect("staged predict");
    let h_staged = staged_session.hessian(&[0.3]).expect("staged hessian");

    assert_eq!(e_staged, e_batch);
    assert_eq!(g_staged, g_batch);
    assert_eq!(h_staged, h_batch);

    // Non-uniform 1D cluster with an outlier at x = 0.4 exercises both terms
    // of derive_embed_scale = kEmbedScaleFactor * (d + 4) * (rms + max_abs).
    let pts_out: [f64; 5] = [0.0, 0.02, -0.02, 0.04, 0.4];
    let es_out: Vec<f64> = pts_out.iter().map(|&x| -x * x + 2.0 * x.powi(3)).collect();
    let gs_out: Vec<f64> = pts_out.iter().map(|&x| -2.0 * x + 6.0 * x * x).collect();
    let mut outlier_session =
        GprCurvatureEngineSession::open(&lib_path, &x_1d, 0.0, &h_1d, HillPolicy::Gp, |cfg| {
            cfg.sigma2 = 1.0e-8;
            cfg.jitter_sigma2 = 1.0e-5;
            cfg.tol_func = 1.0e-4;
            cfg.tol_sol = 1.0e-4;
        })
        .expect("open outlier session");
    outlier_session
        .learn_points(&pts_out, pts_out.len(), &es_out, &gs_out)
        .expect("learn outlier points");
    let h_out = outlier_session.hessian(&[0.2]).expect("outlier hessian");
    // Golden from scripts/verify_goldens.py (numpy=1.26.4, scipy=1.11.4;
    // simplex embedding L = 34.7779, single-stage barrier_strength=1.0 MAP
    // objective on all 5 rows -> w_opt = [3.131015, -8.373818], MAP = -1.77695,
    // analytical posterior Hessian at x = 0.2): H_xx(0.2) = 0.405713239
    // (engine: 0.405713133).
    assert!(
        (h_out[0] - 0.405713239).abs() < 5.0e-6,
        "unexpected outlier hessian at x=0.2: {}",
        h_out[0]
    );
    outlier_session
        .fit()
        .expect("explicit fit on settled session");
    let (var_e, var_g) = outlier_session
        .predict_variance(&[0.0, 0.2], 2)
        .expect("predict_variance on 1D session");
    assert_eq!(var_e.len(), 2);
    assert_eq!(var_g.len(), 2);
    assert!(var_g.iter().all(|v| v.is_finite() && *v >= 0.0));
    // Posterior energy variance at x = 0 and x = 0.2 on this outlier
    // session. An absolute pin, so a global scale of both values fails.
    assert!(
        (var_e[0] - 2.0686964672917762e-8).abs() < 5.0e-12,
        "unexpected variance at x=0: {}",
        var_e[0]
    );
    assert!(
        (var_e[1] - 8.15800777431297e-8).abs() < 5.0e-12,
        "unexpected variance at x=0.2: {}",
        var_e[1]
    );
    assert!(var_e[1] > var_e[0]);

    // Variance-unit (s^2) scaling parity: scaling energies, gradients, and the
    // reference Hessian by s = 8.0 and physical noise variance sigma2 by s^2
    // scales posterior energy and gradient variances by s^2 = 64.0.
    let s = 8.0_f64;
    let es_out_s: Vec<f64> = es_out.iter().map(|&e| s * e).collect();
    let gs_out_s: Vec<f64> = gs_out.iter().map(|&g| s * g).collect();
    let h_1d_s = vec![s * h_1d[0]];
    let mut outlier_scaled =
        GprCurvatureEngineSession::open(&lib_path, &x_1d, 0.0, &h_1d_s, HillPolicy::Gp, |cfg| {
            cfg.sigma2 = 1.0e-8 * s * s;
            cfg.jitter_sigma2 = 1.0e-5;
            cfg.tol_func = 1.0e-4;
            cfg.tol_sol = 1.0e-4;
        })
        .expect("open scaled outlier session");
    outlier_scaled
        .learn_points(&pts_out, pts_out.len(), &es_out_s, &gs_out_s)
        .expect("learn scaled outlier points");
    assert_eq!(outlier_scaled.model_state(), 0);
    outlier_scaled
        .fit()
        .expect("explicit fit on pending session");
    assert_eq!(outlier_scaled.model_state(), 1);
    let (var_e_s, var_g_s) = outlier_scaled
        .predict_variance(&[0.0, 0.2], 2)
        .expect("predict_variance on scaled 1D session");
    for i in 0..2 {
        assert_eq!(
            var_e_s[i] / (s * s),
            var_e[i],
            "variance s^2 parity failed for energy[{i}]"
        );
        assert_eq!(
            var_g_s[i] / (s * s),
            var_g[i],
            "variance s^2 parity failed for grad[{i}]"
        );
    }

    // Accessors, phase transitions, prediction_supported, record_true_calls,
    // and comprehensive input/hyperparameter validation.
    assert_eq!(session.n_dof(), 6);
    assert_eq!(session_1d.n_dof(), 1);
    assert_eq!(session.policy(), HillPolicy::Gp);
    assert_eq!(session.phase(), GprPhase::Surrogate);
    for ph in [GprPhase::Orbit, GprPhase::Hill, GprPhase::Saddle] {
        session.set_phase(ph).expect("set phase");
        assert_eq!(session.phase(), ph);
    }
    let (e_empty, g_empty) = session.predict(&[], 0).expect("empty predict");
    assert!(e_empty.is_empty() && g_empty.is_empty());
    let (e_from_saddle_phase, g_from_saddle_phase) = session
        .predict(&x_ts, 1)
        .expect("predict from non-Surrogate phase restores phase");
    assert_eq!(e_from_saddle_phase, pred_e);
    assert_eq!(g_from_saddle_phase, pred_g);
    assert_eq!(session.phase(), GprPhase::Saddle);

    assert!(session.prediction_supported(&x_ts).expect("supported"));
    assert!(!session
        .prediction_supported(&[0.0; 6])
        .expect("outside support"));
    assert_eq!(
        session.prediction_supported(&[0.0]),
        Err(GprEngineError::Value(
            "gpridge prediction_supported length".to_string()
        ))
    );
    assert_eq!(
        session.prediction_supported(&[f64::NAN, 0.0, 0.0, 1.2, 0.02, 0.0]),
        Err(GprEngineError::Value(
            "gpridge prediction_supported requires finite coordinates".to_string()
        ))
    );

    session.record_true_calls(3, 0).expect("record E");
    session.record_true_calls(2, 1).expect("record G");
    session.record_true_calls(1, 2).expect("record H");
    let st_after = session.stats().expect("stats after record_true_calls");
    assert_eq!(st_after.true_energy_calls, 6);
    assert_eq!(st_after.true_gradient_calls, 3);
    assert_eq!(st_after.true_hessian_calls, 1);
    assert!(matches!(
        session.record_true_calls(1, 99),
        Err(GprEngineError::Runtime(_))
    ));
}

#[cfg(feature = "runtime")]
pub(crate) fn training_window_and_fixed_refits_shape_the_session_fits() {
    use gpridge_sys::session::{GprCurvatureEngineSession, GprPhase, HillPolicy};
    use std::path::Path;

    let libdir = std::env::var("GPRIDGE_LIBDIR").expect(
        "GPRIDGE_LIBDIR must point to the directory containing built libgpridge and libgpr_engine",
    );
    let suffix = if cfg!(target_os = "macos") {
        "dylib"
    } else {
        "so"
    };
    let lib_path = Path::new(&libdir).join(format!("libgpridge.{suffix}"));

    let d = 6;
    let x_ts = vec![0.0, 0.0, 0.0, 1.2, 0.02, 0.0];
    let mut h_ts = vec![0.0; d * d];
    for i in 0..d {
        h_ts[i * d + i] = (i + 1) as f64;
    }
    let lj = |x: &[f64]| {
        let bond: Vec<f64> = (0..3).map(|a| x[3 + a] - x[a]).collect();
        let r = bond.iter().map(|b| b * b).sum::<f64>().sqrt();
        let inv6 = r.powi(-6);
        let e = 4.0 * (inv6 * inv6 - inv6);
        let slope = 24.0 / r * (inv6 - 2.0 * inv6 * inv6);
        let mut g = vec![0.0; 6];
        for a in 0..3 {
            g[3 + a] = slope * bond[a] / r;
            g[a] = -g[3 + a];
        }
        (e, g)
    };
    let rows = |range: std::ops::Range<i32>| {
        let (mut xs, mut energy, mut gradient) = (Vec::new(), Vec::new(), Vec::new());
        for i in range {
            let x = vec![
                0.0,
                0.0,
                0.0,
                1.0 + 0.1 * f64::from(i),
                0.04 * f64::from(i),
                0.0,
            ];
            let (e, g) = lj(&x);
            xs.extend_from_slice(&x);
            energy.push(e);
            gradient.extend_from_slice(&g);
        }
        (xs, energy, gradient)
    };
    let open = || {
        let mut s =
            GprCurvatureEngineSession::open(&lib_path, &x_ts, 0.0, &h_ts, HillPolicy::Gp, |_| {})
                .expect("open session");
        s.set_phase(GprPhase::Orbit).expect("orbit phase");
        s
    };

    // Fixed refits: one full fit, then the later rows are appended.
    let mut fixed = open();
    fixed.set_training(0, true).expect("fixed refits");
    let (xs, e, g) = rows(0..4);
    fixed.learn_points(&xs, e.len(), &e, &g).expect("learn");
    fixed.hessian(&x_ts).expect("first fit");
    let (xs, e, g) = rows(4..6);
    fixed.learn_points(&xs, e.len(), &e, &g).expect("learn");
    fixed.hessian(&x_ts).expect("appended fit");
    let stats = fixed.stats().expect("stats");
    assert_eq!(stats.fits, 1, "one full fit");
    assert_eq!(stats.fixed_appends, 1, "the later rows were appended");
    assert_eq!(stats.observations, 6);

    // A window of two trains on the two most recent rows only, so it matches
    // a session that learned just those rows.
    let mut windowed = open();
    windowed.set_training(2, false).expect("window");
    let (xs, e, g) = rows(0..4);
    windowed.learn_points(&xs, e.len(), &e, &g).expect("learn");
    let mut recent = open();
    let (xs, e, g) = rows(2..4);
    recent.learn_points(&xs, e.len(), &e, &g).expect("learn");
    let q = rows(1..2).0;
    let h_windowed = windowed.hessian(&q).expect("windowed fit");
    let h_recent = recent.hessian(&q).expect("recent fit");
    assert_eq!(h_windowed, h_recent);
    let mut full = open();
    let (xs, e, g) = rows(0..4);
    full.learn_points(&xs, e.len(), &e, &g).expect("learn");
    assert_ne!(full.hessian(&q).expect("full fit"), h_windowed);
}
