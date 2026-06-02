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
        "map_lbfgs_hssvd_rrr_no_imspe_probe",
        "map_lbfgs_hssvd_rrr_preemd",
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
        assert "--profile-dimer-times" in section
        assert '"true"' in section

    struct_section = re.search(
        r"  map_lbfgs_hssvd_rrr_struct_imspe:\n(?P<section>(?:    .*\n)+)",
        config,
    ).group("section")
    assert "--dimer-imspe-soft-threshold" in struct_section
    assert '"1e-7"' in struct_section

    no_imspe_section = re.search(
        r"  map_lbfgs_hssvd_rrr_no_imspe_probe:\n(?P<section>(?:    .*\n)+)",
        config,
    ).group("section")
    assert "--dimer-imspe-history-size" in no_imspe_section
    assert '"0"' in no_imspe_section
    assert "--dimer-imspe-soft-threshold" not in no_imspe_section

    preemd_section = re.search(
        r"  map_lbfgs_hssvd_rrr_preemd:\n(?P<section>(?:    .*\n)+)",
        config,
    ).group("section")
    assert "--dimer-imspe-history-size" in preemd_section
    assert '"0"' in preemd_section
    assert "--dimer-pre-oracle-emd-near-skip" in preemd_section
    assert "--dimer-imspe-soft-threshold" not in preemd_section

    assert "--theta-shift-skip-tol" not in config
    assert "parity:" in config
    assert "  max_evals: 25" in config
    assert "  max_accurate_calls: 26" in config
    assert "  max_outer_iters: 12" in config

    restrict_block = config.split("restrict_configs:", 1)[1]
    assert "  - map_scg_hssvd_rrr" in restrict_block
    assert "  - map_lbfgs_hssvd_rrr" in restrict_block
    assert "  - map_lbfgs_hssvd_rrr_no_imspe_probe" in restrict_block
    assert "  - map_lbfgs_hssvd_rrr_preemd" in restrict_block
    assert "  - map_lbfgs_hssvd_rrr_struct_imspe" in restrict_block
    assert "tshift" not in restrict_block


def test_d016_mapscg_fixture_keeps_no_imspe_probe_separate():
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
    assert "--dimer-imspe-history-size" not in section
    assert "--dimer-imspe-soft-threshold" not in section

    no_imspe_match = re.search(
        r"  map_scg_hssvd_no_imspe_probe:\n(?P<section>(?:    .*\n)+)",
        config,
    )
    assert no_imspe_match is not None
    no_imspe_section = no_imspe_match.group("section")
    assert "--gp-hssvd" in no_imspe_section
    assert "--gp-no-output-norm" in no_imspe_section
    assert "--dimer-imspe-history-size" in no_imspe_section
    assert '"0"' in no_imspe_section

    restrict_block = config.split("restrict_configs:", 1)[1]
    assert "map_scg_hssvd_nonorm" in restrict_block
    assert "map_scg_hssvd_no_imspe_probe" not in restrict_block


def test_elja_aggregate_surfaces_parity_screened_rows():
    aggregate = (ROOT / "bench/elja/workflow/scripts/aggregate.py").read_text()

    assert "accepted = pl.col(\"rc\").fill_null(0) == 0" in aggregate
    assert "screened = pl.col(\"rc\").fill_null(0) == 125" in aggregate
    assert ".filter(accepted).mean()" in aggregate
    assert "accepted_trials" in aggregate
    assert "screened_trials" in aggregate
    assert "parity_reason" in aggregate
    assert "| status |" in aggregate
