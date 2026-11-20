use gpr_optim_sys::safe::{
    check_abi, learn_expert_weights, merge_experts, ExpertMergeRule, KernelExpr, KohKernel,
    KohModel, PriorExpr,
};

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
