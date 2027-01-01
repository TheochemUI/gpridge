//! ABI 1.20 posterior-mean derivatives and harmonic prefactors on a
//! Muller-Brown triatomic: q = (r01, r02, r12) - offset, E = MB(q0, q1) +
//! 50 q2^2. The GP models inverse distances, so it sees all of q.

use std::os::raw::{c_int, c_void};

use gpridge_sys as gpr;
use gpridge_sys::safe;

const OFFSET: [f64; 3] = [2.0, 1.0, 2.5];
const PAIRS: [[usize; 2]; 3] = [[0, 1], [0, 2], [1, 2]];
const MB_MINIMUM: [f64; 3] = [-0.558223634633024, 1.441725841804669, 0.0];
const MB_SADDLE: [f64; 3] = [-0.822001558732732, 0.624312802814871, 0.0];
const MB_INTERMEDIATE: [f64; 3] = [-0.050010822998206, 0.466694104871972, 0.0];

struct Surface {
    scale: f64,
    calls: i32,
}

fn energy(surface: &Surface, x: &[f64]) -> (f64, Vec<f64>) {
    let mut q = [0.0f64; 3];
    let mut unit = [[0.0f64; 3]; 3];
    for (p, pair) in PAIRS.iter().enumerate() {
        let d: Vec<f64> = (0..3)
            .map(|k| x[3 * pair[1] + k] - x[3 * pair[0] + k])
            .collect();
        let r = d.iter().map(|v| v * v).sum::<f64>().sqrt();
        q[p] = r - OFFSET[p];
        for k in 0..3 {
            unit[p][k] = d[k] / r;
        }
    }
    let (e2, g2) = safe::potential_muller_brown(&[q[0], q[1]]).expect("muller-brown");
    let e = surface.scale * (e2 + 50.0 * q[2] * q[2]);
    let gq = [
        surface.scale * g2[0],
        surface.scale * g2[1],
        surface.scale * 100.0 * q[2],
    ];
    let mut g = vec![0.0f64; 9];
    for (p, pair) in PAIRS.iter().enumerate() {
        for k in 0..3 {
            g[3 * pair[1] + k] += gq[p] * unit[p][k];
            g[3 * pair[0] + k] -= gq[p] * unit[p][k];
        }
    }
    (e, g)
}

unsafe extern "C" fn surface_oracle(
    n: c_int,
    x: *const f64,
    e: *mut f64,
    g: *mut f64,
    user_data: *mut c_void,
) {
    let surface = &mut *(user_data as *mut Surface);
    surface.calls += 1;
    let (value, gradient) = energy(surface, std::slice::from_raw_parts(x, n as usize));
    *e = value;
    std::slice::from_raw_parts_mut(g, n as usize).copy_from_slice(&gradient);
}

fn triatomic(q: &[f64; 3]) -> Vec<f64> {
    let (r01, r02, r12) = (q[0] + OFFSET[0], q[1] + OFFSET[1], q[2] + OFFSET[2]);
    let c = (r01 * r01 + r02 * r02 - r12 * r12) / (2.0 * r01 * r02);
    vec![
        0.1,
        -0.2,
        0.3,
        0.1 + r01,
        -0.2,
        0.3,
        0.1 + r02 * c,
        -0.2 + r02 * (1.0 - c * c).sqrt(),
        0.3,
    ]
}

/// A model trained on a 3 x 3 x 3 grid of q around q0.
fn trained(surface: &Surface, q0: &[f64; 3], h: f64) -> (safe::Atoms, safe::Model) {
    let (mut r, mut e, mut g) = (Vec::new(), Vec::new(), Vec::new());
    for i in -1..=1 {
        for j in -1..=1 {
            for k in -1..=1 {
                let q = [
                    q0[0] + h * i as f64,
                    q0[1] + h * j as f64,
                    q0[2] + h * k as f64,
                ];
                let x = triatomic(&q);
                let (ei, gi) = energy(surface, &x);
                r.extend_from_slice(&x);
                e.push(ei);
                g.extend_from_slice(&gi);
            }
        }
    }
    let atoms = safe::Atoms::simple(3).expect("atoms");
    let mut config = safe::model_config_defaults();
    config.max_iter = 60;
    let mut model = safe::Model::create(gpr::gpr_model_type_t_GPR_MODEL_GP).expect("model");
    model.init(&config, &atoms).expect("init");
    model.train(&r, &e, &g, e.len() as i32, 9).expect("train");
    (atoms, model)
}

fn with_mode(mode: gpr::gpr_htst_mode_t) -> gpr::gpr_htst_options_t {
    let mut options = safe::htst_options_defaults();
    options.mode = mode as c_int;
    options
}

pub(crate) fn abi_1_20_mean_hessians_actions_and_uncertainty() {
    let surface = Surface {
        scale: 1.0,
        calls: 0,
    };
    let (_atoms, model) = trained(&surface, &MB_MINIMUM, 0.05);
    let x0 = triatomic(&MB_MINIMUM);
    let x1 = triatomic(&[MB_MINIMUM[0] + 0.02, MB_MINIMUM[1] - 0.01, 0.01]);
    let points: Vec<f64> = x0.iter().chain(x1.iter()).copied().collect();

    let mut report = safe::derivative_report_default();
    let (h, residuals) = model
        .mean_hessian_batch(None, &points, 9, true, &mut report)
        .expect("mean_hessian_batch");
    assert_eq!(h.len(), 2 * 81);
    assert_eq!(report.n_points, 2);
    assert_eq!(report.projected, 0);
    assert_eq!(
        report.energy_unit,
        gpr::gpr_energy_unit_t_GPR_ENERGY_UNIT_NATIVE as c_int
    );
    let residuals = residuals.expect("residuals");
    assert_eq!(residuals.len(), 12);
    let scale = h.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    for b in 0..2 {
        for i in 0..9 {
            for j in 0..9 {
                assert_eq!(h[b * 81 + i * 9 + j], h[b * 81 + j * 9 + i]);
            }
        }
        // The GP of inverse distances is translation invariant; a rotation
        // residual vanishes only where the gradient does.
        for k in 0..3 {
            assert!(
                residuals[b * 6 + k] < 1e-9 * scale,
                "residual {}",
                residuals[b * 6 + k]
            );
        }
        for k in 3..6 {
            assert!(residuals[b * 6 + k].is_finite() && residuals[b * 6 + k] >= 0.0);
        }
    }

    // Two vectors per point; each action is H v of the batched Hessian.
    let v: Vec<f64> = (0..2 * 2 * 9)
        .map(|k| ((k * 7 % 11) as f64 - 5.0) / 5.0)
        .collect();
    let hv = model
        .mean_hessian_action_batch(None, &points, 9, &v, &mut report)
        .expect("mean_hessian_action_batch");
    let unchecked = model
        .mean_hessian_action_batch_unchecked(None, &points, 9, &v, &mut report)
        .expect("unchecked action");
    assert_eq!(hv, unchecked);
    for b in 0..2 {
        for i in 0..2 {
            let row = &v[(b * 2 + i) * 9..(b * 2 + i + 1) * 9];
            let norm = row.iter().map(|a| a * a).sum::<f64>().sqrt();
            for r in 0..9 {
                let dense: f64 = (0..9).map(|c| h[b * 81 + r * 9 + c] * row[c]).sum();
                let got = hv[(b * 2 + i) * 9 + r];
                assert!(
                    (got - dense).abs() <= 1e-12 * scale * norm * 9.0,
                    "{got} vs {dense}"
                );
            }
        }
    }

    let (var_e, var_g) = model
        .posterior_variance_batch(None, &points, 9, &mut report)
        .expect("posterior_variance_batch");
    assert_eq!(var_e.len(), 2);
    assert_eq!(var_g.len(), 18);
    assert!(var_e
        .iter()
        .chain(var_g.iter())
        .all(|v| v.is_finite() && *v >= 0.0));
    assert!((report.max_energy_std - var_e[0].max(var_e[1]).sqrt()).abs() <= 1e-12);

    // Joint covariance of both points: 2 * (1 + 9) channels, symmetric.
    let joint = model
        .posterior_covariance_batch(None, &points, 9, &mut report)
        .expect("posterior_covariance_batch");
    assert_eq!(joint.len(), 400);
    assert!(joint.iter().all(|v| v.is_finite()));
    for i in 0..20 {
        for j in 0..i {
            assert_eq!(joint[20 * i + j], joint[20 * j + i]);
        }
    }

    // var(e_0^T dH e_0) twice: as a bilinear form and as tr(A dH).
    let mut e0 = vec![0.0f64; 18];
    e0[0] = 1.0;
    e0[9] = 1.0;
    let cov = model
        .hessian_bilinear_covariance(None, &points, 9, &e0, &e0, &mut report)
        .expect("hessian_bilinear_covariance");
    assert_eq!(cov.len(), 2);
    let mut a = vec![0.0f64; 2 * 81];
    a[0] = 1.0;
    a[81] = 1.0;
    let var = model
        .hessian_trace_variance(None, &points, 9, &a, &mut report)
        .expect("hessian_trace_variance");
    for b in 0..2 {
        assert!(cov[b] > 0.0);
        assert!(
            (cov[b] - var[b]).abs() <= 1e-10 * cov[b],
            "{} vs {}",
            cov[b],
            var[b]
        );
    }

    // Projected Hessians annihilate the rigid generators.
    let mut projected = safe::derivative_options_defaults();
    projected.project_rigid = 1;
    projected.energy_unit = gpr::gpr_energy_unit_t_GPR_ENERGY_UNIT_EV as c_int;
    projected.length_unit = gpr::gpr_length_unit_t_GPR_LENGTH_UNIT_ANGSTROM as c_int;
    let (hp, _) = model
        .mean_hessian_batch(Some(&projected), &x0, 9, false, &mut report)
        .expect("projected");
    assert_eq!(report.projected, 1);
    assert_eq!(
        report.energy_unit,
        gpr::gpr_energy_unit_t_GPR_ENERGY_UNIT_EV as c_int
    );
    assert_eq!(
        report.length_unit,
        gpr::gpr_length_unit_t_GPR_LENGTH_UNIT_ANGSTROM as c_int
    );
    for i in 0..9 {
        let translated: f64 = (0..3).map(|atom| hp[i * 9 + 3 * atom]).sum();
        assert!(translated.abs() < 1e-9 * scale);
    }

    // Fail closed far from the training set, with the report written.
    let far: Vec<f64> = x0.iter().map(|v| 3.0 * v).collect();
    let mut strict = safe::derivative_options_defaults();
    strict.max_energy_std = 1e-6;
    let mut refused = safe::derivative_report_default();
    let err = model
        .mean_hessian_batch(Some(&strict), &far, 9, false, &mut refused)
        .expect_err("out of support");
    assert_eq!(err.status, gpr::GPR_ERR_OUT_OF_SUPPORT);
    assert!(refused.max_energy_std > 1e-6);
    assert_eq!(refused.max_energy_std_point, 0);
}

pub(crate) fn abi_1_20_condition_fixed_matches_the_new_row() {
    let surface = Surface {
        scale: 1.0,
        calls: 0,
    };
    let (_atoms, mut model) = trained(&surface, &MB_MINIMUM, 0.05);
    let x = triatomic(&[MB_MINIMUM[0] + 0.07, MB_MINIMUM[1] + 0.03, 0.0]);
    let (e, g) = energy(&surface, &x);
    let mut report = safe::derivative_report_default();
    let before = model
        .posterior_variance_batch(None, &x, 9, &mut report)
        .expect("variance before")
        .0[0];
    let out = model
        .condition_fixed(None, &x, &[e], &g, &x, 9, &mut report)
        .expect("condition_fixed");
    assert!(report.factor_appended == 0 || report.factor_appended == 1);
    assert!(out.energy_variance[0] < before);
    assert!((out.energy[0] - e).abs() < 1e-2 * e.abs());

    // Fail-before on asymmetric Hessian, then succeed with exact Hessian and HVP.
    let (_atoms_h, mut model_h) = trained(&surface, &MB_MINIMUM, 0.05);
    let (_atoms_hvp, mut model_hvp) = trained(&surface, &MB_MINIMUM, 0.05);
    let x_min = triatomic(&MB_MINIMUM);
    let (e_min, g_min) = energy(&surface, &x_min);
    let (h_gp, _) = model_h
        .mean_hessian_batch(None, &x_min, 9, false, &mut report)
        .expect("mean hessian");
    let mut h_asym = h_gp.clone();
    h_asym[1] += 1.0;
    let n_before = model_h.n_observations();
    let err = model_h
        .condition_fixed_hessian(
            None,
            &x_min,
            &[e_min],
            &g_min,
            Some(&h_asym),
            &x_min,
            9,
            &mut report,
        )
        .expect_err("asymmetric hessian");
    assert_eq!(err.status, gpr::GPR_ERR_INVALID_ARG);
    assert_eq!(model_h.n_observations(), n_before);

    model_h
        .condition_fixed_hessian(
            None,
            &x_min,
            &[e_min],
            &g_min,
            Some(&h_gp),
            &x_min,
            9,
            &mut report,
        )
        .expect("condition_fixed_hessian");
    let mut hvp_fn = |v: &[f64]| -> Vec<f64> {
        (0..9)
            .map(|i| (0..9).map(|j| h_gp[i * 9 + j] * v[j]).sum())
            .collect()
    };
    model_hvp
        .condition_fixed_hvp(
            None,
            &x_min,
            &[e_min],
            &g_min,
            &mut hvp_fn,
            &x_min,
            9,
            &mut report,
        )
        .expect("condition_fixed_hvp");
    let direct = safe::htst_half_from_hessian(
        None,
        None,
        &h_gp,
        &x_min,
        gpr::gpr_htst_kind_t_GPR_HTST_MINIMUM,
    )
    .expect("from_hessian");
    for m in [&model_h, &model_hvp] {
        let half = safe::htst_half(
            Some(m),
            None,
            None,
            None,
            &x_min,
            gpr::gpr_htst_kind_t_GPR_HTST_MINIMUM,
        )
        .expect("conditioned half");
        assert_eq!(
            half.half.source,
            gpr::gpr_htst_source_t_GPR_HTST_SOURCE_CONDITIONED as c_int
        );
        assert_eq!(half.half.oracle_calls, 0);
        assert!((half.half.ln_sum - direct.half.ln_sum).abs() < 1e-12);
    }
}

pub(crate) fn abi_1_20_refined_half_matches_the_measured_hessian() {
    let mut surface = Surface {
        scale: 1.0,
        calls: 0,
    };
    let (_a, at_minimum) = trained(&surface, &MB_MINIMUM, 0.05);
    let (_b, at_saddle) = trained(&surface, &MB_SADDLE, 0.05);
    let minimum = triatomic(&MB_MINIMUM);
    let saddle = triatomic(&MB_SADDLE);
    let measured_options = with_mode(gpr::gpr_htst_mode_t_GPR_HTST_MEASURED);
    let user = &mut surface as *mut Surface as *mut c_void;

    let mut halves = Vec::new();
    for (model, x, kind) in [
        (&at_minimum, &minimum, gpr::gpr_htst_kind_t_GPR_HTST_MINIMUM),
        (&at_saddle, &saddle, gpr::gpr_htst_kind_t_GPR_HTST_SADDLE),
    ] {
        surface.calls = 0;
        let refined = unsafe {
            safe::htst_half_raw(Some(model), Some(surface_oracle), user, None, None, x, kind)
        }
        .expect("refined");
        assert_eq!(surface.calls, refined.half.oracle_calls);
        assert_eq!(refined.half.oracle_calls, 6);
        assert_eq!(
            refined.half.status,
            gpr::gpr_htst_status_t_GPR_HTST_OK as c_int
        );
        assert_eq!(
            refined.half.source,
            gpr::gpr_htst_source_t_GPR_HTST_SOURCE_REFINED as c_int
        );

        // The closure oracle measures the same Hessian as the raw one.
        let mut calls = 0;
        let mut closure = |p: &[f64]| {
            calls += 1;
            energy(
                &Surface {
                    scale: 1.0,
                    calls: 0,
                },
                p,
            )
        };
        let measured = safe::htst_half(
            None,
            Some(&mut closure),
            Some(&measured_options),
            None,
            x,
            kind,
        )
        .expect("measured");
        assert_eq!(calls, 18);
        assert_eq!(measured.half.oracle_calls, 18);
        assert_eq!(measured.half.ln_sum_std, 0.0);
        assert!((refined.half.ln_sum - measured.half.ln_sum).abs() < 5e-3);

        // SURROGATE needs no oracle and is the half of the mean Hessian.
        let surrogate = safe::htst_half(
            Some(model),
            None,
            Some(&with_mode(gpr::gpr_htst_mode_t_GPR_HTST_SURROGATE)),
            None,
            x,
            kind,
        )
        .expect("surrogate");
        assert_eq!(surrogate.half.oracle_calls, 0);
        let mut report = safe::derivative_report_default();
        let (h, _) = model
            .mean_hessian_batch(None, x, 9, false, &mut report)
            .expect("hessian");
        let direct = safe::htst_half_from_hessian(None, None, &h, x, kind).expect("from hessian");
        assert!((direct.half.ln_sum - surrogate.half.ln_sum).abs() < 1e-12);
        halves.push((refined, measured));
    }
    let (ln_nu, ln_nu_std) =
        safe::htst_ln_prefactor(&halves[0].0.half, &halves[1].0.half).expect("ln nu");
    let (reference, reference_std) =
        safe::htst_ln_prefactor(&halves[0].1.half, &halves[1].1.half).expect("reference");
    assert_eq!(reference_std, 0.0);
    assert!(ln_nu_std >= 0.0);
    assert!((ln_nu - reference).abs() < 1e-2);
    let err = safe::htst_ln_prefactor(&halves[1].0.half, &halves[0].0.half).expect_err("swapped");
    assert_eq!(err.status, gpr::GPR_ERR_INVALID_ARG);
    assert_eq!(halves[0].1.half.omega_scale, 1.0);
    let mut other_unit = halves[0].1.half;
    other_unit.omega_scale = 2.0;
    let err =
        safe::htst_ln_prefactor(&other_unit, &halves[1].1.half).expect_err("mixed omega_scale");
    assert_eq!(err.status, gpr::GPR_ERR_UNIT_MISMATCH);

    // A failing closure is an oracle error, not a value.
    let mut broken = |_: &[f64]| -> (f64, Vec<f64>) { panic!("oracle down") };
    let err = safe::htst_half(
        None,
        Some(&mut broken),
        Some(&measured_options),
        None,
        &minimum,
        gpr::gpr_htst_kind_t_GPR_HTST_MINIMUM,
    )
    .expect_err("broken oracle");
    assert_eq!(err.status, gpr::GPR_ERR_ORACLE);
}

pub(crate) fn abi_1_20_searches_report_their_halves() {
    let mut surface = Surface {
        scale: 1e-2,
        calls: 0,
    };
    let user = &mut surface as *mut Surface as *mut c_void;
    let atoms = safe::Atoms::simple(3).expect("atoms");
    let reactant = triatomic(&MB_MINIMUM);
    let product = triatomic(&MB_INTERMEDIATE);
    let mut config = safe::neb_config_defaults();
    config.verbose = 0;

    safe::request_prefactor(None, None).expect("defaults");
    let neb = unsafe {
        safe::neb_search_gp_raw(
            Some(surface_oracle),
            user,
            &atoms,
            None,
            &reactant,
            &product,
            5,
            &config,
        )
    }
    .expect("neb");
    assert_eq!(surface.calls, neb.oracle_calls());
    for point in [
        gpr::gpr_htst_point_t_GPR_HTST_REACTANT,
        gpr::gpr_htst_point_t_GPR_HTST_TRANSITION,
        gpr::gpr_htst_point_t_GPR_HTST_PRODUCT,
    ] {
        let half = neb.prefactor(point, 9).expect("neb half");
        let last = safe::search_prefactor(point, 9).expect("last search half");
        assert_eq!(half.half.ln_sum.to_bits(), last.half.ln_sum.to_bits());
        assert_eq!(half.frequencies, last.frequencies);
        assert_eq!(
            half.half.source,
            gpr::gpr_htst_source_t_GPR_HTST_SOURCE_SURROGATE as c_int
        );
        assert_eq!(half.half.oracle_calls, 0);
        let unchecked = neb.prefactor_unchecked(point, 9).expect("unchecked");
        assert_eq!(unchecked.half.ln_sum.to_bits(), half.half.ln_sum.to_bits());
    }
    assert_eq!(
        neb.prefactor(gpr::gpr_htst_point_t_GPR_HTST_TRANSITION, 9)
            .unwrap()
            .half
            .kind,
        gpr::gpr_htst_kind_t_GPR_HTST_SADDLE as c_int
    );
    drop(neb);

    let mut off = safe::htst_options_defaults();
    off.enabled = 0;
    safe::request_prefactor(Some(&off), None).expect("disable");
    let neb = unsafe {
        safe::neb_search_gp_raw(
            Some(surface_oracle),
            user,
            &atoms,
            None,
            &reactant,
            &product,
            5,
            &config,
        )
    }
    .expect("neb");
    let err = neb
        .prefactor(gpr::gpr_htst_point_t_GPR_HTST_REACTANT, 9)
        .err()
        .expect("disabled");
    assert_eq!(err.status, gpr::GPR_ERR_UNSUPPORTED);
    let err = safe::search_prefactor_unchecked(gpr::gpr_htst_point_t_GPR_HTST_REACTANT, 9)
        .err()
        .expect("disabled");
    assert_eq!(err.status, gpr::GPR_ERR_UNSUPPORTED);
    safe::request_prefactor(None, None).expect("defaults");

    // A minimizer reports its result as the reactant half.
    let mut min_config = safe::minimize_config_defaults();
    min_config.verbose = 0;
    surface.scale = 1.0;
    surface.calls = 0;
    let start = triatomic(&[MB_MINIMUM[0] + 0.05, MB_MINIMUM[1] - 0.05, 0.02]);
    let (_, _, _, _, calls) =
        unsafe { safe::minimize_raw(Some(surface_oracle), user, &start, &atoms, &min_config) }
            .expect("minimize");
    assert_eq!(surface.calls, calls);
    let half =
        safe::search_prefactor(gpr::gpr_htst_point_t_GPR_HTST_REACTANT, 9).expect("minimum half");
    assert_eq!(
        half.half.kind,
        gpr::gpr_htst_kind_t_GPR_HTST_MINIMUM as c_int
    );
    assert_eq!(half.half.oracle_calls, 0);
    assert!(safe::search_prefactor(gpr::gpr_htst_point_t_GPR_HTST_TRANSITION, 9).is_err());

    // Masses must be one per atom.
    let err = safe::request_prefactor(None, Some(&[1.0, -1.0])).expect_err("negative mass");
    assert_eq!(err.status, gpr::GPR_ERR_INVALID_ARG);
}
