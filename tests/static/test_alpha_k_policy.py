from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_map_alpha_k_partitions_training_points_and_reduces_mean_under_mpi():
    predict = (ROOT / "gpr/ml/gp/Predict.cpp").read_text()
    compact = "".join(predict.split())

    assert "Eigen::VectorXd alpha_k_mean = Eigen::VectorXd::Zero(R_mod.rows())" in predict
    assert "const int mpi_np = alpha_st.nprocs();" in predict
    assert "const int mpi_rank = alpha_st.myrank();" in predict
    assert "const Eigen::Index per_rank =" in predict
    assert "R_matrix.middleRows(slice_start, slice_count)" in predict
    assert "alpha_G_flat_slice.segment(d * slice_count," in predict
    assert "ordered_sum_bcast(alpha_k_mean.data()," in compact
    assert "EG_R_local += alpha_k_mean;" in predict


def test_laplace_alpha_k_has_separate_gate_and_predict_mean_route():
    posterior = (ROOT / "gpr/ml/gp/LaplacePosterior.cpp").read_text()

    assert 'std::getenv("GPR_ALPHA_K_LAPLACE")' in posterior
    assert "laplace::ScopedKernelState alpha_k_kernel_guard" in posterior
    assert "predictMeanAlphaK(" in posterior
    assert "alpha_k_factor_mean" in posterior
