use gpridge_sys::safe::{HessianNoise, HessianSurrogate};

/// Morse energy, slope and curvature of a bond of length `r`.
fn morse(r: f64) -> (f64, f64, f64) {
    let u = (-(r - 1.4)).exp();
    (
        0.17 * (u * u - 2.0 * u),
        0.17 * 2.0 * (u - u * u),
        0.17 * 2.0 * (2.0 * u * u - u),
    )
}

/// A diatomic along z with its gradient and Hessian.
fn bond(r: f64) -> ([f64; 6], f64, [f64; 6], [f64; 36]) {
    let (e, slope, curvature) = morse(r);
    let mut h = [0.0; 36];
    for (axis, k) in [(0, slope / r), (1, slope / r), (2, curvature)] {
        for (a, b, sign) in [(0, 0, 1.0), (0, 3, -1.0), (3, 0, -1.0), (3, 3, 1.0)] {
            h[6 * (a + axis) + b + axis] = sign * k;
        }
    }
    (
        [0.0, 0.0, 0.0, 0.0, 0.0, r],
        e,
        [0.0, 0.0, -slope, 0.0, 0.0, slope],
        h,
    )
}

pub(crate) fn surrogate_learns_a_hessian() {
    let mut model = HessianSurrogate::new(&[1, 1]).expect("create");
    assert_eq!(model.n_coords(), 6);
    assert!(model.fit(true).is_err());
    let noise = HessianNoise::default();
    for r in [1.2, 1.7] {
        let (x, e, g, h) = bond(r);
        model
            .observe(&x, &[e], &g, Some(&h), noise)
            .expect("observe");
    }
    let (x, e, g, _) = bond(1.45);
    model
        .observe(&x, &[e], &g, None, noise)
        .expect("observe without Hessian");
    assert_eq!(model.n_observations(), 3);
    assert!(model.fit(true).expect("fit").is_finite());
    let (scales, signal) = model.hyperparameters().expect("hyperparameters");
    assert_eq!(scales.len(), 1);
    assert!(scales[0] > 0.0 && signal > 0.0);

    let (x, _, _, h) = bond(1.2);
    let found = model.predict(&x).expect("predict");
    assert!((found.hessian[35] - h[35]).abs() < 1e-6);
    let (x, e, _, h) = bond(1.55);
    let found = model.predict(&x).expect("predict");
    assert!((found.energy[0] - e).abs() < 1e-4);
    assert!((found.hessian[35] - h[35]).abs() < 1e-2);
    assert!(model.observe(&x[..3], &[e], &g, None, noise).is_err());
    assert!(HessianSurrogate::new(&[1]).is_err());
}
