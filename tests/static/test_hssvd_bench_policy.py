from pathlib import Path
import os
import re
import subprocess


ROOT = Path(__file__).resolve().parents[2]


def test_hssvd_solve_benchmark_profiles_combined_posterior_weights():
    bench = (ROOT / "benchmarks/bench_hssvd_solve.cpp").read_text()

    assert '"hssvd_split"' in bench
    assert '"hssvd_weights"' in bench
    assert '"hssvd_split_refresh"' in bench
    assert '"hssvd_weights_refresh"' in bench
    assert "posteriorMeanReducedCoeffs(y, SIGMA2)" in bench
    assert "noisyPosteriorWeights(y, SIGMA2)" in bench


def test_hssvd_diagnostic_does_not_refactorize_cholesky_objective():
    decompose = (ROOT / "gpr/ml/gp/Decompose.cpp").read_text()

    decompose_start = decompose.index(
        "bool GaussianProcessRegression::decomposeCovarianceMatrix"
    )
    decompose_end = decompose.index(
        "\n}\n\n}  // namespace gpr", decompose_start
    )
    decompose_body = decompose[decompose_start:decompose_end]
    refresh_start = decompose.index(
        "bool GaussianProcessRegression::refreshFullDataPosteriorHssvd"
    )
    refresh_end = decompose.index(
        "void GaussianProcessRegression::predictPotentialHssvd"
    )
    refresh_body = decompose[refresh_start:refresh_end]
    diagnostic_start = decompose.index(
        "void GaussianProcessRegression::maybeDiagnoseHssvd"
    )
    diagnostic_end = decompose.index("#ifdef GPR_LINALG_SCALAPACK", diagnostic_start)
    diagnostic_body = decompose[diagnostic_start:diagnostic_end]

    assert "maybeDiagnoseHssvd" not in decompose_body
    assert "maybeDiagnoseHssvd();" in refresh_body
    assert "factorizeStableBasisFromTraining" not in diagnostic_body
    assert "x.rows()" not in diagnostic_body
    assert "hssvd_basis_.numObs()" in diagnostic_body


def test_hssvd_condition_number_uses_cached_orthogonal_invariant():
    stable_basis = (ROOT / "gpr/ml/gp/StableBasis.cpp").read_text()

    start = stable_basis.index("double StableBasisND::conditionNumber() const")
    end = stable_basis.index(
        "\n}\n\nEigen::MatrixXd StableBasisND::reconstructKernel", start
    )
    body = stable_basis[start:end]

    assert "BDCSVD" not in body
    assert "condition_number_" in body


def test_hssvd_refresh_distributed_flag_is_scalapack_guarded():
    decompose = (ROOT / "gpr/ml/gp/Decompose.cpp").read_text()
    refresh_start = decompose.index(
        "bool GaussianProcessRegression::refreshFullDataPosteriorHssvd"
    )
    refresh_end = decompose.index(
        "void GaussianProcessRegression::predictPotentialHssvd"
    )
    refresh_body = decompose[refresh_start:refresh_end]

    assert (
        "#ifdef GPR_LINALG_SCALAPACK\n"
        "    training_cholesky_is_distributed_ = false;\n"
        "#endif"
    ) in refresh_body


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
        "map_lbfgs_hssvd_rrr_preemd_nm",
        "map_lbfgs_hssvd_preemd",
        "map_lbfgs_hssvd_rrr_struct_imspe",
    ]:
        section_match = re.search(
            rf"  {name}:\n(?P<section>(?:    .*\n)+)", config
        )
        assert section_match is not None
        section = section_match.group("section")
        assert "--gp-hssvd" in section
        assert "--gp-no-output-norm" in section
        assert "--profile-dimer-times" in section
        assert '"true"' in section
        if name == "map_lbfgs_hssvd_preemd":
            assert "--gp-hssvd-dual-lapack-rrr" not in section
        else:
            assert "--gp-hssvd-dual-lapack-rrr" in section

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

    preemd_nm_section = re.search(
        r"  map_lbfgs_hssvd_rrr_preemd_nm:\n(?P<section>(?:    .*\n)+)",
        config,
    ).group("section")
    assert "--dimer-imspe-history-size" in preemd_nm_section
    assert '"0"' in preemd_nm_section
    assert "--dimer-pre-oracle-emd-near-skip" in preemd_nm_section
    assert "--dimer-imspe-soft-threshold" not in preemd_nm_section
    assert "doi:10.1137/0723046" in preemd_nm_section
    assert "doi:10.1137/S1052623403428208" in preemd_nm_section

    default_dual_preemd_section = re.search(
        r"  map_lbfgs_hssvd_preemd:\n(?P<section>(?:    .*\n)+)",
        config,
    ).group("section")
    assert "--dimer-imspe-history-size" in default_dual_preemd_section
    assert '"0"' in default_dual_preemd_section
    assert "--dimer-pre-oracle-emd-near-skip" in default_dual_preemd_section
    assert "--gp-hssvd-dual-lapack-rrr" not in default_dual_preemd_section
    assert "--dimer-imspe-soft-threshold" not in default_dual_preemd_section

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
    assert "  - map_lbfgs_hssvd_rrr_preemd_nm" in restrict_block
    assert "  - map_lbfgs_hssvd_preemd" in restrict_block
    assert "  - map_lbfgs_hssvd_rrr_struct_imspe" in restrict_block
    assert "tshift" not in restrict_block


def test_d016_maplbfgs_plus3_fixture_is_diagnostic_only():
    config = (
        ROOT / "bench/elja/examples/d016_hssvd_maplbfgs_plus3/config.yaml"
    ).read_text()

    assert "repo: /home/goswami/gpr_optim" in config
    assert "map_lbfgs_hssvd_preemd_plus3:" in config
    assert "--gp-hssvd" in config
    assert "--gp-no-output-norm" in config
    assert "--dimer-pre-oracle-emd-near-skip" in config
    assert "--gp-hssvd-dual-lapack-rrr" not in config
    assert "decision: \"dominated\"" in config
    assert "results: results/d016_hssvd_maplbfgs_plus3" in config
    assert "  max_evals: 28" in config
    assert "  max_accurate_calls: 29" in config
    assert "  max_outer_iters: 15" in config
    assert "trials: 1" in config
    assert "restrict_configs: [map_lbfgs_hssvd_preemd_plus3]" in config
    assert "restrict_systems: [d016]" in config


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

    assert "dependencies = [\"polars>=1\"]" in aggregate
    assert "accepted = (pl.col(\"rc\") == 0).fill_null(False)" in aggregate
    assert "screened = (pl.col(\"rc\") == 125).fill_null(False)" in aggregate
    assert "failed = (~accepted) & (~screened)" in aggregate
    assert ".filter(accepted).mean()" in aggregate
    assert "accepted_trials" in aggregate
    assert "screened_trials" in aggregate
    assert "failed_trials" in aggregate
    assert "parity_reason" in aggregate
    assert "failure_reason" in aggregate
    assert "| status |" in aggregate


def test_elja_aggregate_uv_script_keeps_parse_errors_as_failed_rows(tmp_path):
    good = tmp_path / "good.json"
    bad = tmp_path / "bad.json"
    out_csv = tmp_path / "summary.csv"
    out_md = tmp_path / "summary.md"
    good.write_text(
        """
{
  "system": "d016",
  "config": "arm",
  "ranks": 1,
  "trial": 1,
  "rc": 0,
  "wall_internal_s": 2.5,
  "evals": 20,
  "accurate_calls": 21,
  "accurate_wall_s": 0.8,
  "gp_optimize_wall_s": 1.4,
  "gp_predict_wall_s": 0.2,
  "endpoint_eV": -7.1
}
"""
    )
    bad.write_text("{not-json")

    subprocess.run(
        [
            "uv",
            "run",
            "--script",
            str(ROOT / "bench/elja/workflow/scripts/aggregate.py"),
            "--input",
            str(good),
            str(bad),
            "--csv",
            str(out_csv),
            "--md",
            str(out_md),
            "--baseline",
            "arm",
        ],
        check=True,
        env={**os.environ, "UV_CACHE_DIR": str(tmp_path / "uv-cache")},
    )

    csv_text = out_csv.read_text()
    md = out_md.read_text()
    assert "PARSE_ERROR" in csv_text
    assert "json parse error" in csv_text
    assert "| 1 | `arm` | 1/1 accepted | 2.500" in md
    assert "0/1 accepted, 1 failed: json parse error" in md


def test_elja_aggregate_runs_with_snakemake_script_prelude(tmp_path):
    record = tmp_path / "run.json"
    out_csv = tmp_path / "summary.csv"
    out_md = tmp_path / "summary.md"
    generated = tmp_path / "aggregate_snakemake.py"
    record.write_text(
        """
{
  "system": "d016",
  "config": "arm",
  "ranks": 1,
  "trial": 1,
  "rc": 0,
  "wall_internal_s": 2.5,
  "evals": 20,
  "accurate_calls": 21,
  "accurate_wall_s": 0.8,
  "gp_optimize_wall_s": 1.4,
  "gp_predict_wall_s": 0.2,
  "endpoint_eV": -7.1
}
"""
    )
    aggregate = ROOT / "bench/elja/workflow/scripts/aggregate.py"
    generated.write_text(
        "\n".join(
            [
                "from types import SimpleNamespace",
                "snakemake = SimpleNamespace(",
                f"    input=[r'{record}'],",
                "    output=SimpleNamespace(",
                f"        csv=r'{out_csv}',",
                f"        md=r'{out_md}',",
                "    ),",
                "    params=SimpleNamespace(baseline='arm'),",
                ")",
                aggregate.read_text(),
            ]
        )
    )

    subprocess.run(
        [
            "uv",
            "run",
            "--no-project",
            "--with",
            "polars>=1",
            str(generated),
        ],
        check=True,
        env={**os.environ, "UV_CACHE_DIR": str(tmp_path / "uv-cache")},
    )

    assert "d016,arm,1,1" in out_csv.read_text()
    assert "| 1 | `arm` | 1/1 accepted | 2.500" in out_md.read_text()


def test_elja_benchmark_history_generator_reports_decisions_and_measurements(
    tmp_path,
):
    bench_dir = tmp_path / "bench"
    (bench_dir / "config").mkdir(parents=True)
    (bench_dir / "examples" / "probe").mkdir(parents=True)
    (bench_dir / "results" / "probe").mkdir(parents=True)

    (bench_dir / "config" / "config.yaml").write_text(
        """
---
paths:
  results: results/base
systems:
  d016:
    kind: dimer
configs:
  base_arm:
    uncertainty_mode: map
    hyperparameter_mode: scg
ranks: [1]
trials: 1
"""
    )
    (bench_dir / "examples" / "probe" / "config.yaml").write_text(
        """
---
paths:
  results: results/probe
configs:
  arm:
    uncertainty_mode: map
    hyperparameter_mode: map_lbfgs
    flags: [--gp-hssvd, "true"]
    notes: "Randomized Rayleigh-Ritz probe doi:10.1137/090771806."
    history:
      decision: dominated
      reason: "Higher wall time than exact HS-SVD baseline."
      supplement: true
restrict_configs: [arm]
restrict_systems: [d016]
ranks: [1]
trials: 2
"""
    )
    (bench_dir / "results" / "probe" / "summary.csv").write_text(
        "system,config,ranks,trial,rc,wall_internal_s,evals,accurate_calls,"
        "accurate_wall_s,gp_optimize_wall_s,gp_predict_wall_s,"
        "other_control_wall_s,endpoint_eV,parity_reason\n"
        "d016,arm,1,1,0,2.5,20,21,0.8,1.4,0.2,0.1,-7.1,\n"
        "d016,arm,1,2,125,,26,27,,,,,,outer_iters=13 exceeds max_outer_iters=12\n"
    )
    (bench_dir / "profile_history.csv").write_text(
        "profile,mode,n_configs,reps,Ir,D1mr,DLmr,decision,reason\n"
        "hssvd_cachegrind,hssvd_rand_dual,25,3,20,3,1,dominated,too expensive\n"
    )

    out_org = tmp_path / "history.org"
    out_csv = tmp_path / "history.csv"
    subprocess.run(
        [
            "uv",
            "run",
            "--script",
            str(ROOT / "bench/elja/workflow/scripts/benchmark_history.py"),
            "--bench-dir",
            str(bench_dir),
            "--output",
            str(out_org),
            "--csv",
            str(out_csv),
        ],
        check=True,
        env={**os.environ, "UV_CACHE_DIR": str(tmp_path / "uv-cache")},
    )

    org = out_org.read_text()
    csv_bytes = out_csv.read_bytes()
    csv_text = csv_bytes.decode()
    assert "Elja Benchmark History" in org
    assert "=arm=" in org
    assert "dominated" in org
    assert "2.500" in org
    assert "0.800" in org
    assert "1.400" in org
    assert "doi:10.1137/090771806" in org
    assert "* Profile Table" in org
    assert "=hssvd_rand_dual=" in org
    assert b"\r\n" not in csv_bytes
    assert "accepted_trials" in csv_text
    assert "gp_optimize_wall_mean_s" in csv_text
    assert "other_control_wall_mean_s" in csv_text
    assert "outer_iters=13 exceeds max_outer_iters=12" in csv_text


def test_elja_benchmark_history_is_wired_into_docs_and_pixi():
    script = (ROOT / "bench/elja/workflow/scripts/benchmark_history.py").read_text()
    pixi = (ROOT / "bench/elja/pixi.toml").read_text()
    readme = (ROOT / "bench/elja/README.org").read_text()
    d016 = (ROOT / "bench/elja/examples/d016_hssvd_maplbfgs/config.yaml").read_text()
    dual = (ROOT / "bench/elja/examples/d016_hssvd_dual_variants/config.yaml").read_text()

    assert "dependencies = [\"pyyaml>=6\"]" in script
    assert "def collect_rows" in script
    assert "history      =" in pixi
    assert "pixi run history" in readme
    assert "Benchmark history" in readme
    assert "profile_history.csv" in readme
    assert "load_profile_rows" in script
    assert "current-record" in d016
    assert "screened" in d016
    assert "map_lbfgs_hssvd_rrr_preemd_profile" in d016
    assert "--profile-energy-split" in d016
    assert "--profile-gradient-split" in d016
    assert "doi:10.1137/090771806" in dual
    assert "doi:10.1145/2998442" in dual


def test_elja_run_one_no_parity_flags_have_no_trailing_escape():
    rule = (ROOT / "bench/elja/workflow/rules/run_bench.smk").read_text()

    assert "--cfg-flags {params.cfg_flags:q} {params.parity_flags}" in rule
    assert "--cfg-flags {params.cfg_flags:q} \\\n            {params.parity_flags}" not in rule
