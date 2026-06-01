from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_hssvd_solve_benchmark_profiles_combined_posterior_weights():
    bench = (ROOT / "benchmarks/bench_hssvd_solve.cpp").read_text()

    assert '"hssvd_split"' in bench
    assert '"hssvd_weights"' in bench
    assert '"hssvd_split_refresh"' in bench
    assert '"hssvd_weights_refresh"' in bench
    assert "posteriorMeanReducedCoeffs(y, SIGMA2)" in bench
    assert "noisyPosteriorWeights(y, SIGMA2)" in bench
