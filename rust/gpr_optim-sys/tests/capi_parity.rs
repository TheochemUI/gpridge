use std::os::raw::{c_double, c_int, c_long, c_void};
use std::ptr;

use gpr_optim_sys as gpr;
use gpr_optim_sys::safe;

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
    let map_iters = model.fit_iterations();
    assert!(
        map_iters == 18 || map_iters == 14,
        "unexpected MAP fit_iterations {map_iters}"
    );
    assert!(!model.fit_stop_reason().is_empty());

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

    model.set_sigma2(1e-4).expect("set_sigma2");
    assert!((model.sigma2().expect("sigma2") - 1e-4).abs() < 1e-12);

    let (ml, lengthscales) = model
        .train_marginal_likelihood(&r, &e, &g, n_obs as i32, n_coords as i32)
        .expect("train_marginal_likelihood");
    assert!(ml.n_lengthscales > 0);
    // Rgmin counts SCG steps plus the L-BFGS fallback. Builtin SCG
    // reports its own steps. MAP 18 selects the rgmin pair.
    let expected_ml_iters = if map_iters == 18 { 28 } else { 18 };
    assert_eq!(ml.optimizer_iterations, expected_ml_iters);
    assert_eq!(model.fit_iterations(), expected_ml_iters);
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

struct DimerRows {
    r: Vec<f64>,
    e: Vec<f64>,
    g: Vec<f64>,
    oracle_calls: usize,
}

impl DimerRows {
    const N_COORDS: usize = 6;

    fn new() -> Self {
        DimerRows {
            r: Vec::new(),
            e: Vec::new(),
            g: Vec::new(),
            oracle_calls: 0,
        }
    }

    fn evaluate(&mut self, distance: f64) {
        let x = [0.0, 0.0, 0.0, distance, 0.0, 0.0];
        let (energy, gradient) = safe::potential_lj(&x, 2, 1.0, 1.0).expect("lj");
        self.oracle_calls += 1;
        self.r.extend_from_slice(&x);
        self.e.push(energy);
        self.g.extend_from_slice(&gradient);
    }

    fn row(&self, i: usize) -> (&[f64], &[f64], &[f64]) {
        let n = Self::N_COORDS;
        (&self.r[i * n..(i + 1) * n], &self.e[i..i + 1], &self.g[i * n..(i + 1) * n])
    }
}

fn fitted_dimer_model(rows: &mut DimerRows) -> safe::Model {
    for distance in [0.95, 1.05, 1.2, 1.4, 1.7] {
        rows.evaluate(distance);
    }
    let atoms = safe::Atoms::simple(2).expect("atoms");
    let mut model = safe::Model::create(gpr::gpr_model_type_t_GPR_MODEL_GP).expect("model");
    let mut cfg = safe::model_config_defaults();
    cfg.max_iter = 100;
    cfg.report_level = 0;
    model.init(&cfg, &atoms).expect("init");
    let (_, lengthscales) = model
        .train_marginal_likelihood(&rows.r, &rows.e, &rows.g, 5, DimerRows::N_COORDS as i32)
        .expect("train_marginal_likelihood");
    assert!(lengthscales[0].is_finite() && lengthscales[0] > 0.0);
    model
}

// A model driven through the C API directly, without the safe wrapper.
struct RawModel {
    model: gpr::gpr_model_t,
    atoms: gpr::gpr_atoms_t,
}

impl RawModel {
    fn fitted(rows: &DimerRows, n_rows: usize) -> Self {
        let n_coords = DimerRows::N_COORDS;
        unsafe {
            let atoms = gpr::gpr_atoms_create_simple(2);
            let model = gpr::gpr_model_create(gpr::gpr_model_type_t_GPR_MODEL_GP);
            assert!(!atoms.is_null() && !model.is_null());
            let mut cfg = gpr::gpr_model_config_defaults();
            cfg.max_iter = 100;
            cfg.report_level = 0;
            assert_eq!(gpr::gpr_model_init(model, &cfg, atoms), gpr::GPR_SUCCESS);
            let mut report = std::mem::zeroed::<gpr::gpr_marginal_likelihood_report_t>();
            let mut lengthscale = 0.0f64;
            let (r, e, g) = (&rows.r[..n_rows * n_coords], &rows.e[..n_rows], &rows.g[..n_rows * n_coords]);
            assert_eq!(
                gpr::gpr_model_train_marginal_likelihood_checked(
                    model, r.as_ptr(), r.len(), e.as_ptr(), e.len(), g.as_ptr(), g.len(),
                    n_rows as c_int, n_coords as c_int, &mut report, &mut lengthscale, 1,
                ),
                gpr::GPR_SUCCESS
            );
            RawModel { model, atoms }
        }
    }

    fn rows_agree(&mut self, r: &[f64], e: &[f64], g: &[f64]) -> (c_int, f64) {
        let mut verdict: c_int = -7;
        let mut evidence = -7.0f64;
        let status = unsafe {
            gpr::gpr_model_rows_agree_checked(
                self.model, r.as_ptr(), r.len(), e.as_ptr(), e.len(), g.as_ptr(), g.len(), 1,
                DimerRows::N_COORDS as c_int, gpr::gpr_conv_norm_t_GPR_NORM_L2 as c_int,
                &mut verdict, &mut evidence,
            )
        };
        assert_eq!(status, gpr::GPR_SUCCESS);
        (verdict, evidence)
    }

    fn append_fixed(&mut self, r: &[f64], e: &[f64], g: &[f64]) {
        let status = unsafe {
            gpr::gpr_model_append_fixed_checked(
                self.model, r.as_ptr(), r.len(), e.as_ptr(), e.len(), g.as_ptr(), g.len(), 1,
                DimerRows::N_COORDS as c_int,
            )
        };
        assert_eq!(status, gpr::GPR_SUCCESS);
    }

    fn train_warm(&mut self, rows: &DimerRows, n_rows: usize) {
        let n_coords = DimerRows::N_COORDS;
        let (r, e, g) = (&rows.r[..n_rows * n_coords], &rows.e[..n_rows], &rows.g[..n_rows * n_coords]);
        let status = unsafe {
            gpr::gpr_model_train_warm_checked(
                self.model, r.as_ptr(), r.len(), e.as_ptr(), e.len(), g.as_ptr(), g.len(),
                n_rows as c_int, n_coords as c_int,
            )
        };
        assert_eq!(status, gpr::GPR_SUCCESS);
    }

    fn hyperparameters(&self) -> (f64, f64, f64) {
        let (mut lengthscale, mut magn_sigma2, mut sigma2) = (0.0f64, 0.0f64, 0.0f64);
        unsafe {
            assert_eq!(gpr::gpr_model_n_lengthscales(self.model), 1);
            assert_eq!(gpr::gpr_model_get_lengthscales(self.model, &mut lengthscale), gpr::GPR_SUCCESS);
            assert_eq!(gpr::gpr_model_get_magn_sigma2(self.model, &mut magn_sigma2), gpr::GPR_SUCCESS);
            assert_eq!(gpr::gpr_model_get_sigma2(self.model, &mut sigma2), gpr::GPR_SUCCESS);
        }
        (lengthscale, magn_sigma2, sigma2)
    }
}

impl Drop for RawModel {
    fn drop(&mut self) {
        unsafe {
            gpr::gpr_model_destroy(self.model);
            gpr::gpr_atoms_destroy(self.atoms);
        }
    }
}

fn verdict_code(verdict: safe::RowsVerdict) -> c_int {
    match verdict {
        safe::RowsVerdict::Unmeasurable => gpr::gpr_rows_verdict_t_GPR_ROWS_UNMEASURABLE as c_int,
        safe::RowsVerdict::Consistent => gpr::gpr_rows_verdict_t_GPR_ROWS_CONSISTENT as c_int,
        safe::RowsVerdict::Contradicted => gpr::gpr_rows_verdict_t_GPR_ROWS_CONTRADICTED as c_int,
    }
}

// The evidence gate: rows the posterior explains are appended at fixed
// hyperparameters, a contradicted row is answered by one warm refit. The fitted
// hyperparameters, and so the evidence totals, depend on the optimizer and the
// BLAS of the build, so the wrapper is compared with a model driven through the
// C API directly in the same process: the same calls on the same rows return
// the same bits. The verdicts, the laws of the one-nat budget and the oracle
// and refit counts hold for every build.
#[test]
fn rows_agree_gate_appends_and_refits() {
    let n_coords = DimerRows::N_COORDS;
    let mut rows = DimerRows::new();
    let mut model = fitted_dimer_model(&mut rows);
    let mut reference = RawModel::fitted(&rows, 5);
    let norm = gpr::gpr_conv_norm_t_GPR_NORM_L2;
    let fitted_lengthscale = model.lengthscales().expect("lengthscales")[0];
    let expected = [
        safe::RowsVerdict::Consistent,
        safe::RowsVerdict::Consistent,
        safe::RowsVerdict::Contradicted,
    ];
    assert_eq!(
        model.lengthscales().expect("lengthscales")[0].to_bits(),
        reference.hyperparameters().0.to_bits()
    );
    let mut appends = 0;
    let mut warm_refits = 0;
    let mut previous_total = 0.0;
    for (k, distance) in [1.3, 1.5, 0.8].into_iter().enumerate() {
        rows.evaluate(distance);
        let n_rows = 5 + k + 1;
        let (r, e, g) = rows.row(n_rows - 1);
        let agreement = model
            .rows_agree(r, e, g, 1, n_coords as i32, norm)
            .expect("rows_agree");
        assert_eq!(agreement.verdict, expected[k]);
        let (reference_verdict, reference_evidence) = reference.rows_agree(r, e, g);
        assert_eq!(verdict_code(agreement.verdict), reference_verdict, "row {k}");
        assert_eq!(agreement.evidence_nats.to_bits(), reference_evidence.to_bits(), "row {k}");
        assert_eq!(
            agreement.verdict == safe::RowsVerdict::Contradicted,
            agreement.evidence_nats >= 1.0
        );
        assert!(agreement.evidence_nats >= previous_total);
        previous_total = agreement.evidence_nats;
        assert_eq!(model.n_observations(), (n_rows - 1) as i32);
        if agreement.verdict == safe::RowsVerdict::Consistent {
            model
                .append_fixed(r, e, g, 1, n_coords as i32)
                .expect("append_fixed");
            reference.append_fixed(r, e, g);
            appends += 1;
        } else {
            model
                .train_warm(&rows.r, &rows.e, &rows.g, n_rows as i32, n_coords as i32)
                .expect("train_warm");
            reference.train_warm(&rows, n_rows);
            warm_refits += 1;
            previous_total = 0.0;
        }
        assert_eq!(model.n_observations(), n_rows as i32);
    }
    assert_eq!(appends, 2);
    assert_eq!(warm_refits, 1);
    assert_eq!(rows.oracle_calls, 8);
    let refitted_lengthscale = model.lengthscales().expect("lengthscales")[0];
    assert!(refitted_lengthscale.is_finite() && refitted_lengthscale > 0.0);
    assert!(
        (refitted_lengthscale - fitted_lengthscale).abs() > 1e-3,
        "the warm refit must move the length scale"
    );
    let (lengthscale, magn_sigma2, sigma2) = reference.hyperparameters();
    assert_eq!(
        model.lengthscales().expect("lengthscales")[0].to_bits(),
        lengthscale.to_bits(),
        "the warm-refit length scale differs from the C API's"
    );
    assert_eq!(model.magn_sigma2().expect("magn_sigma2").to_bits(), magn_sigma2.to_bits());
    assert_eq!(model.sigma2().expect("sigma2").to_bits(), sigma2.to_bits());
}

// Forces alone are never judged: a row whose forces are the posterior mean
// but whose energy is a hundred posterior spreads off contradicts the
// posterior with exactly (100^2 - 1) / 2 nats whatever the optimizer, and a
// row without its energy is refused.
#[test]
fn rows_agree_judges_the_energy_and_refuses_a_missing_one() {
    let n_coords = DimerRows::N_COORDS;
    let mut rows = DimerRows::new();
    let mut model = fitted_dimer_model(&mut rows);
    let norm = gpr::gpr_conv_norm_t_GPR_NORM_L2;
    rows.evaluate(1.3);
    let (r, e, g) = rows.row(5);
    let (mean_energy, mean_gradient, variance_energy, _) =
        model.predict_full(r).expect("predict_full");
    assert!(variance_energy > 0.0);
    let surprised = [mean_energy + 100.0 * variance_energy.sqrt()];
    let agreement = model
        .rows_agree(r, &surprised, &mean_gradient, 1, n_coords as i32, norm)
        .expect("rows_agree");
    assert_eq!(agreement.verdict, safe::RowsVerdict::Contradicted);
    assert!((agreement.evidence_nats - 4999.5).abs() < 1e-12 * 4999.5);
    let refused = model.rows_agree(r, &e[..0], g, 1, n_coords as i32, norm);
    assert_eq!(
        refused.expect_err("an absent energy is refused").status,
        gpr::GPR_ERR_INVALID_ARG
    );
}

// A handle kept after gpr_model_destroy is refused with the typed error
// before any field is read.
#[test]
fn rows_agree_and_train_warm_refuse_a_destroyed_model_handle() {
    let n_coords = DimerRows::N_COORDS;
    let mut rows = DimerRows::new();
    for distance in [0.95, 1.05, 1.2, 1.4, 1.7, 1.3] {
        rows.evaluate(distance);
    }
    unsafe {
        let atoms = gpr::gpr_atoms_create_simple(2);
        assert!(!atoms.is_null());
        let model = gpr::gpr_model_create(gpr::gpr_model_type_t_GPR_MODEL_GP);
        assert!(!model.is_null());
        let mut cfg = gpr::gpr_model_config_defaults();
        cfg.max_iter = 100;
        cfg.report_level = 0;
        assert_eq!(gpr::gpr_model_init(model, &cfg, atoms), gpr::GPR_SUCCESS);
        assert_eq!(
            gpr::gpr_model_train_checked(
                model,
                rows.r.as_ptr(),
                5 * n_coords,
                rows.e.as_ptr(),
                5,
                rows.g.as_ptr(),
                5 * n_coords,
                5,
                n_coords as i32,
            ),
            gpr::GPR_SUCCESS
        );
        gpr::gpr_model_destroy(model);

        let (r, e, g) = rows.row(5);
        let mut verdict: c_int = -7;
        let mut evidence: c_double = -7.0;
        assert_eq!(
            gpr::gpr_model_rows_agree_checked(
                model,
                r.as_ptr(),
                r.len(),
                e.as_ptr(),
                e.len(),
                g.as_ptr(),
                g.len(),
                1,
                n_coords as i32,
                gpr::gpr_conv_norm_t_GPR_NORM_L2 as c_int,
                &mut verdict,
                &mut evidence,
            ),
            gpr::GPR_ERR_NULL_HANDLE
        );
        assert_eq!(verdict, -7);
        assert_eq!(evidence, -7.0);
        assert_eq!(
            gpr::gpr_model_train_warm_checked(
                model,
                rows.r.as_ptr(),
                5 * n_coords,
                rows.e.as_ptr(),
                5,
                rows.g.as_ptr(),
                5 * n_coords,
                5,
                n_coords as i32,
            ),
            gpr::GPR_ERR_NULL_HANDLE
        );
        gpr::gpr_atoms_destroy(atoms);
    }
}
