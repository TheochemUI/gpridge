use gpr_optim_sys::safe::{
    bq_derivative_integrate, bq_free_energy_profile, bq_lattice_generating_vector,
    bq_lattice_integrate, bq_matern_mixture_rule, bq_symmetric_integrate, bq_symmetric_nodes,
    BqKernel, BqMeasure,
};

#[test]
fn derivative_integral_recovers_a_smooth_function_within_four_sigma() {
    let mut x = Vec::new();
    let mut directions = Vec::new();
    let mut y = Vec::new();
    let mut noise = Vec::new();
    for a in [0.1_f64, 0.5, 0.9] {
        for b in [0.1_f64, 0.5, 0.9] {
            x.extend([a, b]);
            directions.extend([0.0, 0.0]);
            y.push(a.sin() * b.cos());
            noise.push(0.0);
            x.extend([a, b]);
            directions.extend([1.0, 0.0]);
            y.push(a.cos() * b.cos());
            noise.push(1e-12);
        }
    }
    let exact = (1.0 - 1.0_f64.cos()) * 1.0_f64.sin();
    let out = bq_derivative_integrate(
        BqKernel::SquaredExponential,
        BqMeasure::LebesgueBox,
        &[0.7, 0.7],
        1.5,
        &[0.0, 0.0],
        &[1.0, 1.0],
        0,
        false,
        &x,
        &directions,
        &y,
        &noise,
    )
    .expect("derivative integral");
    assert!(out.variance > 0.0);
    assert!((out.mean - exact).abs() <= 4.0 * out.variance.sqrt());
    assert_eq!(out.weights.len(), y.len());
}

#[test]
fn free_energy_profile_end_point_is_path_independent() {
    let mut positions = Vec::new();
    let mut tangents = Vec::new();
    let mut forces = Vec::new();
    let nodes = [0.0_f64, 0.35, 0.7, 1.05];
    let mut count = 0;
    for a in nodes {
        for b in nodes {
            let angle = 0.4 * f64::from(count);
            let (t0, t1) = (angle.cos(), angle.sin());
            let (g0, g1) = (2.0 * a + 0.3 * b, b + 0.3 * a);
            positions.extend([a, b]);
            tangents.extend([t0, t1]);
            forces.push(-(g0 * t0 + g1 * t1));
            count += 1;
        }
    }
    let errors = vec![1e-4; count as usize];
    let run = |path: &[f64]| {
        bq_free_energy_profile(
            BqKernel::SquaredExponential,
            &[1.2, 1.2],
            4.0,
            -1.0,
            &positions,
            &tangents,
            &forces,
            &errors,
            path,
        )
        .expect("profile")
    };
    let straight = run(&[0.0, 0.0, 0.5, 0.5, 1.0, 1.0]);
    let detour = run(&[0.0, 0.0, 1.0, 0.0, 1.0, 1.0]);
    assert_eq!(straight.mean[2].to_bits(), detour.mean[2].to_bits());
    assert!((straight.mean[2] - 1.8).abs() <= 4.0 * straight.covariance[8].sqrt());
}

#[test]
fn symmetric_nodes_and_integral() {
    let generators = [0.0, 0.0, 0.5, 0.0, 0.5, 0.5, 0.9, 0.3];
    let nodes = bq_symmetric_nodes(2, false, &generators).expect("nodes");
    assert_eq!(nodes.orbit_sizes, vec![1, 4, 4, 8]);
    assert_eq!(nodes.n_nodes, 17);
    let values: Vec<f64> = nodes
        .nodes
        .chunks(2)
        .map(|p| (-(p[0] * p[0] + p[1] * p[1])).exp())
        .collect();
    let out = bq_symmetric_integrate(
        BqKernel::SquaredExponential,
        BqMeasure::LebesgueBox,
        &[0.8, 0.8],
        1.0,
        &[-2.0, -2.0],
        &[2.0, 2.0],
        false,
        true,
        &generators,
        &values,
    )
    .expect("integral");
    let erf2 = 0.995_322_265_018_952_7_f64;
    assert!((out.mean - std::f64::consts::PI * erf2 * erf2).abs() <= 4.0 * out.variance.sqrt());
}

#[test]
fn lattice_and_mixture() {
    let shape = [0.5; 3];
    let z = bq_lattice_generating_vector(101, 2, &shape).expect("z");
    assert_eq!(z[0], 1);
    let values: Vec<f64> = (0..101)
        .map(|i| {
            1.0 + z
                .iter()
                .enumerate()
                .map(|(d, zd)| {
                    let t = (f64::from(i) * f64::from(*zd) / 101.0).fract();
                    0.3 * (2.0 * std::f64::consts::PI * t).cos() / (d as f64 + 1.0)
                })
                .sum::<f64>()
        })
        .collect();
    let out = bq_lattice_integrate(&z, &[], 2, &shape, 1.0, 1e-10, true, true, &values)
        .expect("lattice");
    assert!((out.mean - 1.0).abs() <= 4.0 * out.variance.sqrt());
    let rule = bq_matern_mixture_rule(2.5, 0.0).expect("rule");
    assert_eq!(rule.weights.len(), rule.variance_multipliers.len());
    assert!(rule.kernel_error_bound >= 0.0);
}
