from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_production_hssvd_rrr_dual_uses_value_range_tail_cut():
    decompose = (ROOT / "gpr/ml/gp/Decompose.cpp").read_text()
    start = decompose.index("bool GaussianProcessRegression::factorizeStableBasisFromTraining")
    body = decompose[
        start:
        decompose.index("bool GaussianProcessRegression::refreshFullDataPosteriorHssvd", start)
    ]

    assert "factorizeKernelLapackRrr(" in body
    assert "/*allow_value_range=*/true" in body
