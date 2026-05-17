from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_incremental_cholesky_append_uses_block_update_not_full_refactor():
    header = (ROOT / "gpr/ml/GaussianProcessRegression.h").read_text()
    decompose = (ROOT / "gpr/ml/gp/Decompose.cpp").read_text()

    assert "tryIncrementalCholeskyAppend" in header
    assert "incrementalCholeskyUpdatesForTesting" in header
    assert "incremental_cholesky_cache_valid_" in header
    assert "bottomRightCorner(delta_n, delta_n)" in decompose
    assert "triangularView<Eigen::Lower>().solve(B)" in decompose
    assert "incremental_cholesky_updates_for_testing_" in decompose
