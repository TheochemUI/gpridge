use gpridge_sys::safe::{
    BqBasis, BqKernel, ParameterSearch, PsearchAxis, ScalarHyperparameters, ScalarSurrogate,
};

fn wave(x: f64) -> f64 {
    (6.0 * x).sin()
}

pub(crate) fn surrogate_observes_row_noise_and_predicts() {
    let x: Vec<f64> = (0..12).map(|i| f64::from(i) / 11.0).collect();
    let y: Vec<f64> = x.iter().map(|&v| wave(v)).collect();
    let noise = vec![1e-6; 12];
    let mut model = ScalarSurrogate::new(1, BqKernel::Matern52Isotropic).expect("create");
    assert_eq!(model.dimension(), 1);
    model
        .set_hyperparameters(&ScalarHyperparameters {
            length_scales: vec![0.3],
            signal_variance: 1.0,
            noise_variance: 0.5,
        })
        .expect("hyperparameters");
    model.observe(&x, &y, Some(&noise)).expect("observe");
    assert_eq!(model.n_observations(), 12);
    assert!(model.observe(&x[..1], &y[..1], None).is_err());
    assert!(model.fit(None).expect("fit").is_finite());
    let (mean, latent) = model.predict(&[x[2]], 0.0).expect("predict");
    assert!((mean[0] - y[2]).abs() < 1e-3);
    let (_, noisy) = model.predict(&[x[2]], 0.04).expect("predict");
    assert!((noisy[0] * noisy[0] - latent[0] * latent[0] - 0.04).abs() < 1e-12);

    model
        .set_kernel(BqKernel::SquaredExponential)
        .expect("kernel");
    model.set_mean_basis(BqBasis::Constant).expect("basis");
    assert!(model.fit(Some(2)).expect("optimize").is_finite());
    assert_eq!(
        model.hyperparameters().expect("read").length_scales.len(),
        1
    );
    assert!(ScalarSurrogate::new(1, BqKernel::Matern32Product).is_err());
}

pub(crate) fn search_proposes_on_listed_axes() {
    let mut search = ParameterSearch::new(
        &[0.0, 1.0],
        &[1.0, 9.0],
        Some(&[PsearchAxis::Linear, PsearchAxis::Integer]),
        BqKernel::SquaredExponential,
        false,
    )
    .expect("create");
    assert_eq!(search.dimension(), 2);
    search
        .set_allowed_values(1, &[1.0, 3.0, 9.0], false)
        .expect("allowed values");
    assert!(search.best().is_err());
    let batch = search.propose(3).expect("propose");
    assert_eq!(batch.len(), 6);
    let losses: Vec<f64> = batch.chunks(2).map(|row| row[0] + row[1]).collect();
    search
        .observe(&batch, &losses, None, None)
        .expect("observe");
    let (x, loss) = search.best().expect("best");
    assert_eq!(x.len(), 2);
    assert_eq!(loss, losses.iter().copied().fold(f64::INFINITY, f64::min));
    assert_eq!(search.propose(2).expect("propose").len(), 4);
}
