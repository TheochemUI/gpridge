from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_scg_gradient_uses_training_alpha_k_for_sexpat_quadratic_term():
    header = (ROOT / "gpr/covariance_functions/SexpatCF.h").read_text()
    impl = (ROOT / "gpr/covariance_functions/SexpatCF.cpp").read_text()
    gradient = (ROOT / "gpr/ml/GaussianProcessRegression.inl").read_text()

    assert "trainingGradientAlphaK" in header
    assert "void SexpatCF::trainingGradientAlphaK" in impl
    assert "alpha_k_quadratic" in gradient
    assert "cov_func.trainingGradientAlphaK" in gradient
