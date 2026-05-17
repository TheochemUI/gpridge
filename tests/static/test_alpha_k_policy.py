from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_map_alpha_k_uses_root_owned_ordered_broadcast_under_mpi():
    predict = (ROOT / "gpr/ml/gp/Predict.cpp").read_text()
    compact = "".join(predict.split())

    assert "Eigen::VectorXd alpha_k_mean = Eigen::VectorXd::Zero(R_mod.rows())" in predict
    assert "if (!alpha_st.is_root()) alpha_k_mean.setZero();" in predict
    assert "ordered_sum_bcast(alpha_k_mean.data()," in compact
    assert "EG_R_local += alpha_k_mean;" in predict


def test_laplace_alpha_k_has_separate_gate_and_predict_mean_route():
    posterior = (ROOT / "gpr/ml/gp/LaplacePosterior.cpp").read_text()

    assert 'std::getenv("GPR_ALPHA_K_LAPLACE")' in posterior
    assert "laplace::ScopedKernelState alpha_k_kernel_guard" in posterior
    assert "predictMeanAlphaK(" in posterior
    assert "alpha_k_factor_mean" in posterior
