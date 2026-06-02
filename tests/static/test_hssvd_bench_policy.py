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


def test_d016_maplbfgs_fixture_keeps_force_call_baseline_only():
    config = (
        ROOT / "bench/elja/examples/d016_hssvd_maplbfgs/config.yaml"
    ).read_text()

    assert "repo: /home/goswami/gpr_optim" in config

    for name in [
        "map_scg_hssvd_rrr",
        "map_lbfgs_hssvd_rrr",
        "map_lbfgs_hssvd_rrr_struct_imspe",
    ]:
        section_match = re.search(
            rf"  {name}:\n(?P<section>(?:    .*\n)+)", config
        )
        assert section_match is not None
        section = section_match.group("section")
        assert "--gp-hssvd" in section
        assert "--gp-no-output-norm" in section
        assert "--gp-hssvd-dual-lapack-rrr" in section

    struct_section = re.search(
        r"  map_lbfgs_hssvd_rrr_struct_imspe:\n(?P<section>(?:    .*\n)+)",
        config,
    ).group("section")
    assert "--dimer-imspe-soft-threshold" in struct_section
    assert '"1e-7"' in struct_section

    assert "--theta-shift-skip-tol" not in config

    restrict_block = config.split("restrict_configs:", 1)[1]
    assert "  - map_scg_hssvd_rrr" in restrict_block
    assert "  - map_lbfgs_hssvd_rrr" in restrict_block
    assert "  - map_lbfgs_hssvd_rrr_struct_imspe" in restrict_block
    assert "tshift" not in restrict_block


def test_d016_mapscg_fixture_disables_imspe_for_plain_hssvd():
    config = (
        ROOT / "bench/elja/examples/d016_hssvd_mapscg/config.yaml"
    ).read_text()

    assert "repo: /home/goswami/gpr_optim" in config

    section_match = re.search(
        r"  map_scg_hssvd_nonorm:\n(?P<section>(?:    .*\n)+)",
        config,
    )
    assert section_match is not None
    section = section_match.group("section")
    assert "--gp-hssvd" in section
    assert "--gp-no-output-norm" in section
    assert "--dimer-imspe-history-size" in section
    assert '"0"' in section
    assert "--dimer-imspe-soft-threshold" not in section
