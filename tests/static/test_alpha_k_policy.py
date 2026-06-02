from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]


def test_map_alpha_k_partitions_training_points_and_reduces_mean_under_mpi():
    predict = (ROOT / "gpr/ml/gp/Predict.cpp").read_text()
    compact = "".join(predict.split())

    assert 'std::getenv("GPR_ALPHA_K_GG")' not in predict
    assert "use_alpha_k_predict_mean_" in predict
    assert (
        "Eigen::VectorXd alpha_k_mean = Eigen::VectorXd::Zero(R_mod.rows())" in predict
    )
    assert "const int mpi_np = alpha_st.nprocs();" in predict
    assert "const int mpi_rank = alpha_st.myrank();" in predict
    assert "const Eigen::Index per_rank =" in predict
    assert "R_matrix.middleRows(slice_start, slice_count)" in predict
    assert "alpha_G_flat_slice.segment(d * slice_count," in predict
    assert "ordered_sum_bcast(alpha_k_mean.data()," in compact
    assert "EG_R_local += alpha_k_mean;" in predict


def test_laplace_alpha_k_has_separate_gate_and_predict_mean_route():
    posterior = (ROOT / "gpr/ml/gp/LaplacePosterior.cpp").read_text()

    assert 'std::getenv("GPR_ALPHA_K_LAPLACE")' not in posterior
    assert "use_alpha_k_laplace_mean_" in posterior
    assert "laplace::ScopedKernelState alpha_k_kernel_guard" in posterior
    assert "predictMeanAlphaK(" in posterior
    assert "alpha_k_factor_mean" in posterior


def test_hssvd_dual_predict_uses_alpha_k_mean_route():
    decompose = (ROOT / "gpr/ml/gp/Decompose.cpp").read_text()
    match = re.search(
        r"void GaussianProcessRegression::predictPotentialHssvdDual"
        r"\(Observation& image1\)\n\{(?P<body>.*?)\n\}",
        decompose,
        flags=re.S,
    )

    assert match is not None
    body = match.group("body")
    assert "predictMeanAlphaK(" in body
    assert "hssvd_dual_predict_weights_.head(num_train_pts)" in body
    assert "hssvd_dual_predict_weights_" in body


def test_alpha_k_gates_are_public_parameters():
    structures = (ROOT / "structures/Structures.h").read_text()
    schema = (ROOT / "schema/gprd_params.capnp").read_text()
    capnp_loader = (ROOT / "managers/io/CapnProtoManager.cpp").read_text()
    bindings = (ROOT / "python/gpr_optim/_core.cpp").read_text()
    api = (ROOT / "python/gpr_optim/_api.py").read_text()

    for key in ("use_alpha_k_predict_mean", "use_alpha_k_laplace_mean"):
        assert key in structures
        assert key in bindings
        assert f'"{key}": True' in api

    assert "useAlphaKPredictMean @4 :Bool = true;" in schema
    assert "useAlphaKLaplaceMean @5 :Bool = true;" in schema
    assert "getUseAlphaKPredictMean" in capnp_loader
    assert "getUseAlphaKLaplaceMean" in capnp_loader
    assert (
        "use_alpha_k_predict_mean_ = parameters.use_alpha_k_predict_mean.value"
        in (ROOT / "gpr/ml/GaussianProcessRegression.cpp").read_text()
    )
    assert (
        "use_alpha_k_laplace_mean_ = parameters.use_alpha_k_laplace_mean.value"
        in (ROOT / "gpr/ml/GaussianProcessRegression.cpp").read_text()
    )
    stubs = (ROOT / "python/gpr_optim/_core.pyi").read_text()
    assert "get_use_alpha_k_predict_mean" in stubs
    assert "get_use_alpha_k_laplace_mean" in stubs
