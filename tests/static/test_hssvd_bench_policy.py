from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]


def test_hssvd_solve_benchmark_profiles_combined_posterior_weights():
    bench = (ROOT / "benchmarks/bench_hssvd_solve.cpp").read_text()

    assert '"hssvd_split"' in bench
    assert '"hssvd_weights"' in bench
    assert '"hssvd_split_refresh"' in bench
    assert '"hssvd_weights_refresh"' in bench
    assert "posteriorMeanReducedCoeffs(y, SIGMA2)" in bench
    assert "noisyPosteriorWeights(y, SIGMA2)" in bench


def test_d016_maplbfgs_stationarity_skip_arms_keep_exact_hssvd_rrr():
    config = (
        ROOT / "bench/elja/examples/d016_hssvd_maplbfgs/config.yaml"
    ).read_text()

    assert "repo: /home/goswami/gpr_optim" in config

    for name, tol in {
        "map_lbfgs_hssvd_rrr_tshift_1em3": "1e-3",
        "map_lbfgs_hssvd_rrr_tshift_1em2": "1e-2",
        "map_lbfgs_hssvd_rrr_tshift_5em2": "5e-2",
    }.items():
        section_match = re.search(
            rf"  {name}:\n(?P<section>(?:    .*\n)+)", config
        )
        assert section_match is not None
        section = section_match.group("section")
        assert "hyperparameter_mode: map_lbfgs" in section
        assert "--gp-hssvd" in section
        assert "--gp-no-output-norm" in section
        assert "--gp-hssvd-dual-lapack-rrr" in section
        assert "--theta-shift-skip-tol" in section
        assert f'"{tol}"' in section

    restrict_block = config.split("restrict_configs:", 1)[1]
    for name in [
        "map_lbfgs_hssvd_rrr_tshift_1em3",
        "map_lbfgs_hssvd_rrr_tshift_1em2",
        "map_lbfgs_hssvd_rrr_tshift_5em2",
    ]:
        assert f"  - {name}" in restrict_block
