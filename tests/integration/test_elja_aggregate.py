import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
AGGREGATE = ROOT / "bench/elja/workflow/scripts/aggregate.py"
BENCHMARK_HISTORY = ROOT / "bench/elja/workflow/scripts/benchmark_history.py"
MAKE_HERMES_INPUTS = ROOT / "bench/elja/workflow/scripts/make_hermes_inputs.py"


def _snakemake_env(tmp_path: Path) -> dict[str, str]:
    cache = tmp_path / "cache"
    cache.mkdir()
    return {**os.environ, "XDG_CACHE_HOME": str(cache)}


def _load_aggregate() -> ModuleType:
    spec = importlib.util.spec_from_file_location("elja_aggregate", AGGREGATE)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_benchmark_history() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "elja_benchmark_history", BENCHMARK_HISTORY
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_make_hermes_inputs() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "elja_make_hermes_inputs", MAKE_HERMES_INPUTS
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_record(path: Path, rc: int = 0) -> None:
    path.write_text(
        f"""
{{
  "system": "d016",
  "config": "arm",
  "ranks": 1,
  "trial": 1,
  "rc": {rc},
  "wall_internal_s": 2.5,
  "evals": 20,
  "accurate_calls": 21,
  "accurate_wall_s": 0.8,
  "gp_optimize_wall_s": 1.4,
  "gp_predict_wall_s": 0.2,
  "endpoint_eV": -7.1
}}
"""
    )


def test_aggregate_keeps_parse_errors_as_failed_rows(tmp_path):
    pytest.importorskip("polars")
    aggregate = _load_aggregate()
    good = tmp_path / "good.json"
    bad = tmp_path / "bad.json"
    out_csv = tmp_path / "summary.csv"
    out_md = tmp_path / "summary.md"
    _write_record(good)
    bad.write_text("{not-json")

    aggregate.aggregate_json_records([good, bad], out_csv, out_md, "arm")

    csv_text = out_csv.read_text()
    md = out_md.read_text()
    assert "PARSE_ERROR" in csv_text
    assert "json parse error" in csv_text
    assert "| 1 | `arm` | 1/1 accepted | 2.500" in md
    assert "0/1 accepted, 1 failed: json parse error" in md


def test_aggregate_runs_with_snakemake_script_prelude(tmp_path):
    pytest.importorskip("polars")
    record = tmp_path / "run.json"
    out_csv = tmp_path / "summary.csv"
    out_md = tmp_path / "summary.md"
    generated = tmp_path / "aggregate_snakemake.py"
    _write_record(record)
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
                AGGREGATE.read_text(),
            ]
        )
    )

    subprocess.run([sys.executable, str(generated)], check=True)

    assert "d016,arm,1,1" in out_csv.read_text()
    assert "| 1 | `arm` | 1/1 accepted | 2.500" in out_md.read_text()


def test_generated_baker_and_hermes_restrictions_are_union():
    history = _load_benchmark_history()
    cfg = {
        "systems": {},
        "generated_baker_systems": {
            "labels": ["02_hcch", "03_h2co"],
            "restrict_systems": True,
        },
        "generated_hermes_systems": {
            "spin_counts": {"singlet": 2, "doublet": 1},
            "restrict_systems": True,
        },
    }

    history.materialize_generated_baker_systems(cfg)
    history.materialize_generated_hermes_systems(cfg)

    assert cfg["restrict_systems"] == [
        "baker_02_hcch",
        "baker_03_h2co",
        "hermes_singlet_000",
        "hermes_singlet_001",
        "hermes_doublet_000",
    ]


def test_generated_baker_variants_materialize_oie_and_oci_namespaces():
    history = _load_benchmark_history()
    cfg = {
        "systems": {},
        "generated_baker_systems": {
            "labels": ["01_hcn", "02_hcch"],
            "nimages": 18,
            "converged_force": 0.0514221,
            "max_iterations": 1000,
            "idpp": True,
            "sidpp": True,
            "sidpp_geodesic": True,
            "potential": "metatomic",
            "model": "bench_data/petmad/pet-mad-s-v1.5.0.pt",
            "restrict_systems": True,
            "variants": {
                "gp_oie": {"prefix": "baker_gp_oie", "use_mmf": False},
                "gp_oci_oie": {
                    "prefix": "baker_gp_oci_oie",
                    "use_mmf": True,
                },
            },
        },
    }

    generated = history.materialize_generated_baker_systems(cfg)

    assert generated == [
        "baker_gp_oie_01_hcn",
        "baker_gp_oie_02_hcch",
        "baker_gp_oci_oie_01_hcn",
        "baker_gp_oci_oie_02_hcch",
    ]
    assert cfg["restrict_systems"] == generated
    assert cfg["systems"]["baker_gp_oie_01_hcn"]["use_mmf"] is False
    assert cfg["systems"]["baker_gp_oci_oie_01_hcn"]["use_mmf"] is True
    assert (
        cfg["systems"]["baker_gp_oie_02_hcch"]["model"]
        == "bench_data/petmad/pet-mad-s-v1.5.0.pt"
    )
    assert cfg["systems"]["baker_gp_oie_01_hcn"]["sidpp"] is True
    assert cfg["systems"]["baker_gp_oie_01_hcn"]["sidpp_geodesic"] is True
    assert "reparam_period" not in cfg["systems"]["baker_gp_oie_01_hcn"]


def test_baker_hssvd_np1_points_at_uma_aoti_omol_packages():
    yaml_text = (ROOT / "bench/repro/config/baker_hssvd_np1.yaml").read_text()
    baker_cfg = yaml.safe_load(yaml_text)
    baker = baker_cfg["generated_baker_systems"]
    assert baker["nimages"] == 18
    assert baker["converged_force"] == 0.0514221
    assert baker["idpp"] is True
    assert baker["sidpp"] is True
    assert baker["sidpp_geodesic"] is True
    assert baker["potential"] == "uma"
    assert baker["task_name"] == "omol"
    assert baker["model"] == "bench_data/uma/uma-s-1p1-omol-<label>.pt2"
    assert baker["variants"]["gp_oie"]["use_mmf"] is False
    assert baker["variants"]["gp_oci_oie"]["use_mmf"] is True
    assert "pet-mad" not in yaml_text.lower()
    assert "omat" not in baker["model"]
    assert "omat" not in baker["task_name"]

    history = _load_benchmark_history()
    spec = dict(baker)
    spec.pop("baseline_csv", None)
    cfg = {"systems": {}, "generated_baker_systems": spec}
    generated = history.materialize_generated_baker_systems(cfg)
    assert "baker_gp_oie_01_hcn" in generated
    hcn = cfg["systems"]["baker_gp_oie_01_hcn"]
    assert hcn["model"] == "bench_data/uma/uma-s-1p1-omol-hcn.pt2"
    assert hcn["task_name"] == "omol"
    assert hcn["potential"] == "uma"
    assert hcn["nimages"] == 18
    assert hcn["converged_force"] == 0.0514221
    assert hcn["sidpp"] is True
    assert hcn["sidpp_geodesic"] is True
    assert hcn["uma_charge"] == 0
    assert hcn["uma_spin"] == 1
    assert (
        cfg["systems"]["baker_gp_oie_10_tetrazine"]["model"]
        == "bench_data/uma/uma-s-1p1-omol-10_tetrazine.pt2"
    )
    cyclopropyl = cfg["systems"]["baker_gp_oie_05_cyclopropyl"]
    assert cyclopropyl["model"] == "bench_data/uma/uma-s-1p1-omol-05_cyclopropyl.pt2"
    assert cyclopropyl["uma_spin"] == 2
    assert (
        cfg["systems"]["baker_gp_oie_08_formyloxyethyl"]["model"]
        == "bench_data/uma/uma-s-1p1-omol-08_formyloxyethyl.pt2"
    )
    labels = [k for k in cfg["systems"] if k.startswith("baker_gp_oie_")]
    models = [cfg["systems"][k]["model"] for k in labels]
    assert len(set(models)) == len(models)
    anion = cfg["systems"]["baker_gp_oie_16_h2po4_anion"]
    assert anion["model"] == "bench_data/uma/uma-s-1p1-omol-16_h2po4_anion.pt2"
    assert anion["uma_charge"] == -1
    assert anion["uma_spin"] == 1
    cation = cfg["systems"]["baker_gp_oie_20_hconh3_cation"]
    assert cation["uma_charge"] == 1
    assert cation["uma_spin"] == 1
    ch3o = cfg["systems"]["baker_gp_oie_04_ch3o"]
    assert ch3o["uma_charge"] == 0
    assert ch3o["uma_spin"] == 2


def test_generated_baker_systems_attach_baseline_call_and_wall_parity(tmp_path):
    history = _load_benchmark_history()
    baseline = tmp_path / "baker_bench.csv"
    baseline.write_text(
        "System,Calls_MMF,Time_MMF\n01_hcn,177,5.66434\n02_hcch,300,8.22853\n"
    )
    cfg = {
        "systems": {},
        "generated_baker_systems": {
            "baseline_csv": str(baseline),
            "baseline_calls_column": "Calls_MMF",
            "baseline_time_column": "Time_MMF",
            "labels": ["01_hcn"],
            "restrict_systems": True,
        },
    }

    history.materialize_generated_baker_systems(cfg)

    parity = cfg["systems"]["baker_01_hcn"]["parity"]
    assert parity == {
        "max_evals": 176,
        "max_accurate_calls": 176,
        "max_internal_wall_s": 5.66434,
    }


def test_generated_baker_systems_null_time_column_omits_wall_parity(tmp_path):
    history = _load_benchmark_history()
    baseline = tmp_path / "baker_bench.csv"
    baseline.write_text("System,Calls_MMF,Time_MMF\n01_hcn,177,5.66434\n")
    cfg = {
        "systems": {},
        "generated_baker_systems": {
            "baseline_csv": str(baseline),
            "baseline_calls_column": "Calls_MMF",
            "baseline_time_column": None,
            "labels": ["01_hcn"],
            "restrict_systems": True,
        },
    }

    history.materialize_generated_baker_systems(cfg)

    assert cfg["systems"]["baker_01_hcn"]["parity"] == {
        "max_evals": 176,
        "max_accurate_calls": 176,
    }


def test_generated_hermes_systems_attach_gprd_or_idimer_call_and_wall_parity(
    tmp_path,
):
    history = _load_benchmark_history()
    primary = tmp_path / "gprd.csv"
    fallback = tmp_path / "idimer.csv"
    primary.write_text(
        "pes_calls,tot_time,success,mol_id,spin\n"
        "16,97.71,true,000,singlets\n"
        ",,false,001,singlets\n"
    )
    fallback.write_text(
        "pes_calls,tot_time,success,mol_id,spin\n"
        "79,348.764,true,000,singlets\n"
        "42,512.5,true,001,singlets\n"
    )
    cfg = {
        "systems": {},
        "generated_hermes_systems": {
            "baseline_csv": str(primary),
            "fallback_baseline_csv": str(fallback),
            "baseline_time_column": "tot_time",
            "spin_counts": {"singlet": 2},
            "restrict_systems": True,
        },
    }

    history.materialize_generated_hermes_systems(cfg)

    assert cfg["systems"]["hermes_singlet_000"]["parity"] == {
        "max_evals": 15,
        "max_accurate_calls": 15,
        "max_internal_wall_s": 97.71,
    }
    assert cfg["systems"]["hermes_singlet_001"]["parity"] == {
        "max_evals": 41,
        "max_accurate_calls": 41,
        "max_internal_wall_s": 512.5,
    }


def test_generated_hermes_systems_default_to_dimension_stable_force_norm():
    history = _load_benchmark_history()
    cfg = {
        "systems": {},
        "generated_hermes_systems": {
            "spin_counts": {"singlet": 1, "doublet": 1},
            "restrict_systems": True,
        },
    }

    generated = history.materialize_generated_hermes_systems(cfg)

    assert generated == ["hermes_singlet_000", "hermes_doublet_000"]
    assert cfg["restrict_systems"] == generated
    for system in generated:
        assert cfg["systems"][system]["convergence_force_norm"] == "max_force_on_atom"
        assert cfg["systems"][system]["pos"].startswith("bench_data/hermes/")
        assert "sidpp_geodesic" not in cfg["systems"][system]
        assert "reparam_period" not in cfg["systems"][system]


def test_prep_hermes_uses_generated_params_and_displacement_root(tmp_path):
    if shutil.which("snakemake") is None:
        pytest.skip("snakemake is not installed")

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "pixi.toml").write_text("[workspace]\n")
    hermes_zip = tmp_path / "sella_si_data.zip"
    hermes_zip.write_bytes(b"zip placeholder")
    params_toml = tmp_path / "hermes_params.toml"
    params_toml.write_text("[problem]\n")
    schema = tmp_path / "gprd_params.capnp"
    schema.write_text("@0x9ffe5ee8b2bd5ed9;\n")
    displacement_root = tmp_path / "eon_displacements"
    displacement_root.mkdir()

    config = tmp_path / "config.yaml"
    config.write_text(
        f"""
configs:
  map_scg:
    uncertainty_mode: map
    hyperparameter_mode: scg
    flags: []
paths:
  repo: "{repo}"
  build_dir: "build"
  results: "{tmp_path / "results"}"
  pixi_env: scalapack
ranks: [1]
trials: 1
restrict_configs: [map_scg]
generated_hermes_systems:
  spin_counts:
    singlet: 1
  restrict_systems: true
hermes_zip: "{hermes_zip}"
hermes_params_toml: "{params_toml}"
hermes_params_schema: "{schema}"
hermes_displacement_root: "{displacement_root}"
resources:
  default_runtime: 90
  default_mem_mb: 120000
"""
    )

    proc = subprocess.run(
        [
            "snakemake",
            "-s",
            "workflow/Snakefile",
            "--configfile",
            str(config),
            "--cores",
            "1",
            "--dry-run",
            "prep_hermes_all",
            "--printshellcmds",
        ],
        cwd=ROOT / "bench/elja",
        env=_snakemake_env(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )

    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert f"--params-toml {params_toml}" in output
    assert f"--schema {schema}" in output
    assert f"--displacement-root {displacement_root}" in output
    assert "--params-template" not in output


def test_make_hermes_inputs_copies_softest_mode_displacement(tmp_path):
    helper = _load_make_hermes_inputs()
    source = tmp_path / "eon" / "singlets" / "000"
    source.mkdir(parents=True)
    (source / "pos.con").write_text("pos from eon\n")
    (source / "direction.dat").write_text("1 0 0\n")
    (source / "displacement.con").write_text("displacement from eon\n")
    out = tmp_path / "out"

    assert helper.copy_displacement_inputs(tmp_path / "eon", "singlet", "000", out)

    assert (out / "pos.con").read_text() == "pos from eon\n"
    assert (out / "direction.dat").read_text() == "1 0 0\n"
    assert (out / "displacement.con").read_text() == "displacement from eon\n"


def test_benchmark_history_preserves_prior_unmaterialized_rows():
    history = _load_benchmark_history()
    current = [
        {
            "suite": "examples:fixture",
            "config_file": "examples/fixture/config.yaml",
            "results_dir": "results/fixture",
            "system": "d016",
            "ranks": 1,
            "config": "map_scg_hssvd_nonorm",
            "uncertainty_mode": "map",
            "hyperparameter_mode": "scg",
            "decision": "record",
            "decision_reason": "",
            "supplement": 0,
            "n_trials": 1,
            "accepted_trials": "",
            "screened_trials": "",
            "failed_trials": "",
            "wall_mean_s": "",
            "evals_mean": "",
            "accurate_calls_mean": "",
            "endpoint_eV": "",
            "parity_reason": "",
            "dois": "",
            "provenance": "",
            "notes": "Fixture source note.",
            "flags": "--gp-hssvd true",
        }
    ]
    prior = [
        {
            "suite": "examples:fixture",
            "config_file": "examples/fixture/config.yaml",
            "results_dir": "results/fixture",
            "system": "d016",
            "ranks": "1",
            "config": "map_scg_hssvd_nonorm",
            "decision": "screened",
            "decision_reason": "Prior parity screen.",
            "supplement": "1",
            "n_trials": "3",
            "accepted_trials": "0",
            "screened_trials": "3",
            "failed_trials": "0",
            "wall_mean_s": "",
            "evals_mean": "",
            "accurate_calls_mean": "",
            "endpoint_eV": "",
            "parity_reason": "outer_iters=13 exceeds max_outer_iters=12",
            "dois": "10.1137/090771806",
            "provenance": "Accepted ledger row.",
            "notes": "Curated screened-row note.",
        }
    ]

    merged = history.merge_prior_history_rows(current, prior)

    assert merged[0]["decision"] == "screened"
    assert merged[0]["decision_reason"] == "Prior parity screen."
    assert merged[0]["supplement"] == "1"
    assert merged[0]["n_trials"] == "3"
    assert merged[0]["screened_trials"] == "3"
    assert merged[0]["parity_reason"] == "outer_iters=13 exceeds max_outer_iters=12"
    assert merged[0]["dois"] == "10.1137/090771806"
    assert merged[0]["provenance"] == "Accepted ledger row."
    assert merged[0]["notes"] == "Curated screened-row note."
    assert merged[0]["flags"] == "--gp-hssvd true"


def test_benchmark_history_reuses_prior_rows_for_planned_aggregates():
    history = _load_benchmark_history()
    current = [
        {
            "suite": "examples:fixture",
            "config_file": "examples/fixture/config.yaml",
            "results_dir": "results/fixture",
            "system": "d016,baker_02_hcch",
            "ranks": "1,2,4",
            "config": "map_scg_hssvd_nonorm",
            "decision": "record",
            "n_trials": 1,
            "accepted_trials": "",
            "screened_trials": "",
            "failed_trials": "",
            "_history_explicit": False,
        }
    ]
    prior = [
        {
            "suite": "examples:fixture",
            "config_file": "examples/fixture/config.yaml",
            "results_dir": "results/fixture",
            "system": "d016",
            "ranks": "1",
            "config": "map_scg_hssvd_nonorm",
            "decision": "screened",
            "n_trials": "1",
            "accepted_trials": "0",
            "screened_trials": "1",
            "failed_trials": "0",
        },
        {
            "suite": "examples:fixture",
            "config_file": "examples/fixture/config.yaml",
            "results_dir": "results/fixture",
            "system": "baker_02_hcch",
            "ranks": "1",
            "config": "map_scg_hssvd_nonorm",
            "decision": "record",
            "n_trials": "1",
            "accepted_trials": "1",
            "screened_trials": "0",
            "failed_trials": "0",
        },
    ]

    merged = history.merge_prior_history_rows(current, prior)

    assert [row["system"] for row in merged] == ["d016", "baker_02_hcch"]
    assert [row["decision"] for row in merged] == ["screened", "record"]


def test_benchmark_history_replaces_stale_unmeasured_plan_rows():
    history = _load_benchmark_history()
    current = [
        {
            "suite": "examples:fixture",
            "config_file": "examples/fixture/config.yaml",
            "results_dir": "results/fixture",
            "system": "d016,baker_02_hcch",
            "ranks": "16",
            "config": "map_scg_hssvd_nonorm",
            "decision": "record",
            "n_trials": 1,
            "accepted_trials": "",
            "screened_trials": "",
            "failed_trials": "",
            "_history_explicit": True,
        }
    ]
    prior = [
        {
            "suite": "examples:fixture",
            "config_file": "examples/fixture/config.yaml",
            "results_dir": "results/fixture",
            "system": "d016,baker_02_hcch",
            "ranks": "1,2,4,8,16",
            "config": "map_scg_hssvd_nonorm",
            "decision": "record",
            "n_trials": "1",
            "accepted_trials": "",
            "screened_trials": "",
            "failed_trials": "",
        },
        {
            "suite": "examples:fixture",
            "config_file": "examples/fixture/config.yaml",
            "results_dir": "results/fixture",
            "system": "d016",
            "ranks": "1",
            "config": "map_scg_hssvd_nonorm",
            "decision": "screened",
            "n_trials": "1",
            "accepted_trials": "0",
            "screened_trials": "1",
            "failed_trials": "0",
        },
    ]

    merged = history.merge_prior_history_rows(current, prior)

    assert [row["ranks"] for row in merged] == ["16", "1"]
    assert [row["system"] for row in merged] == ["d016,baker_02_hcch", "d016"]


def test_benchmark_history_replaces_stale_plan_rows_after_results_dir_change():
    history = _load_benchmark_history()
    current = [
        {
            "suite": "examples:fixture",
            "config_file": "examples/fixture/config.yaml",
            "results_dir": "results/current",
            "system": "d016,baker_02_hcch",
            "ranks": "16",
            "config": "map_scg_hssvd_nonorm",
            "decision": "record",
            "n_trials": 1,
            "accepted_trials": "",
            "screened_trials": "",
            "failed_trials": "",
            "_history_explicit": True,
        }
    ]
    prior = [
        {
            "suite": "examples:fixture",
            "config_file": "examples/fixture/config.yaml",
            "results_dir": "results/old",
            "system": "d016,baker_02_hcch",
            "ranks": "1,2,4,8,16",
            "config": "map_scg_hssvd_nonorm",
            "decision": "record",
            "n_trials": "1",
            "accepted_trials": "",
            "screened_trials": "",
            "failed_trials": "",
        },
        {
            "suite": "examples:fixture",
            "config_file": "examples/fixture/config.yaml",
            "results_dir": "results/old",
            "system": "d016",
            "ranks": "1",
            "config": "map_scg_hssvd_nonorm",
            "decision": "record",
            "n_trials": "1",
            "accepted_trials": "1",
            "screened_trials": "0",
            "failed_trials": "0",
        },
    ]

    merged = history.merge_prior_history_rows(current, prior)

    assert [(row["results_dir"], row["ranks"]) for row in merged] == [
        ("results/current", "16"),
        ("results/old", "1"),
    ]


def test_benchmark_history_collects_explicit_repro_config(tmp_path):
    history = _load_benchmark_history()
    bench_dir = tmp_path / "bench/elja"
    (bench_dir / "config").mkdir(parents=True)
    (bench_dir / "examples").mkdir()
    (bench_dir / "config/config.yaml").write_text(
        """
configs:
  map_scg:
    uncertainty_mode: map
    hyperparameter_mode: scg
    flags: []
    notes: Base arm.
paths:
  results: results/base
ranks: [1]
trials: 1
systems:
  d016:
    kind: dimer
"""
    )
    repro_config = tmp_path / "bench/repro/config/probe.yaml"
    repro_config.parent.mkdir(parents=True)
    repro_config.write_text(
        """
paths:
  results: ../repro/results/probe
restrict_configs: [map_scg]
restrict_systems: [d016]
"""
    )

    rows = history.collect_rows(bench_dir, [repro_config])

    assert len(rows) == 1
    assert rows[0]["suite"] == "repro:config:probe.yaml"
    assert rows[0]["config_file"] == "../repro/config/probe.yaml"
    assert rows[0]["results_dir"] == "../repro/results/probe"
    assert rows[0]["system"] == "d016"


def test_dimer_force_norm_override_reaches_run_command(tmp_path):
    if shutil.which("snakemake") is None:
        pytest.skip("snakemake is not installed")

    repo = tmp_path / "repo"
    build = repo / "build"
    build.mkdir(parents=True)
    binary = build / "gprd"
    binary.write_text("#!/usr/bin/env bash\nexit 0\n")
    binary.chmod(0o755)

    config = tmp_path / "config.yaml"
    config.write_text(
        f"""
configs:
  map_scg:
    uncertainty_mode: map
    hyperparameter_mode: scg
    flags: []
paths:
  repo: "{repo}"
  build_dir: "build"
  results: "{tmp_path / "results"}"
  pixi_env: scalapack
ranks: [1]
trials: 1
restrict_configs: [map_scg]
restrict_systems: [hermes_doublet_018]
systems:
  hermes_doublet_018:
    kind: dimer
    pos: pos.con
    orient: direction.dat
    config_bin: params.bin
    potential: metatomic
    model: model.pt
    convergence_force_norm: max_force_on_atom
resources:
  default_runtime: 90
  default_mem_mb: 120000
"""
    )

    proc = subprocess.run(
        [
            "snakemake",
            "-s",
            "workflow/Snakefile",
            "--configfile",
            str(config),
            "--cores",
            "1",
            "--dry-run",
            "--printshellcmds",
        ],
        cwd=ROOT / "bench/elja",
        env=_snakemake_env(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )

    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "--convergence-force-norm max_force_on_atom" in output


def test_system_parity_reaches_run_command(tmp_path):
    if shutil.which("snakemake") is None:
        pytest.skip("snakemake is not installed")

    repo = tmp_path / "repo"
    build = repo / "build"
    build.mkdir(parents=True)
    binary = build / "gprd"
    binary.write_text("#!/usr/bin/env bash\nexit 0\n")
    binary.chmod(0o755)

    config = tmp_path / "config.yaml"
    config.write_text(
        f"""
configs:
  map_scg:
    uncertainty_mode: map
    hyperparameter_mode: scg
    flags: []
paths:
  repo: "{repo}"
  build_dir: "build"
  results: "{tmp_path / "results"}"
  pixi_env: scalapack
ranks: [1]
trials: 1
restrict_configs: [map_scg]
restrict_systems: [d016]
systems:
  d016:
    kind: dimer
    pos: pos.con
    orient: direction.dat
    config_bin: params.bin
    potential: metatomic
    model: model.pt
    parity:
      max_evals: 23
      max_accurate_calls: 23
resources:
  default_runtime: 90
  default_mem_mb: 120000
"""
    )

    proc = subprocess.run(
        [
            "snakemake",
            "-s",
            "workflow/Snakefile",
            "--configfile",
            str(config),
            "--cores",
            "1",
            "--dry-run",
            "--printshellcmds",
        ],
        cwd=ROOT / "bench/elja",
        env=_snakemake_env(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )

    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "--max-evals 23 --max-accurate-calls 23" in output


def test_run_one_trial_declares_snakemake_benchmark(tmp_path):
    if shutil.which("snakemake") is None:
        pytest.skip("snakemake is not installed")

    repo = tmp_path / "repo"
    build = repo / "build"
    build.mkdir(parents=True)
    binary = build / "gprd"
    binary.write_text("#!/usr/bin/env bash\nexit 0\n")
    binary.chmod(0o755)

    results = tmp_path / "results"
    config = tmp_path / "config.yaml"
    config.write_text(
        f"""
configs:
  map_scg:
    uncertainty_mode: map
    hyperparameter_mode: scg
    flags: []
paths:
  repo: "{repo}"
  build_dir: "build"
  results: "{results}"
  pixi_env: scalapack
ranks: [1]
trials: 1
restrict_configs: [map_scg]
restrict_systems: [d016]
systems:
  d016:
    kind: dimer
    pos: pos.con
    orient: direction.dat
    config_bin: params.bin
    potential: metatomic
    model: model.pt
resources:
  default_runtime: 90
  default_mem_mb: 120000
"""
    )

    proc = subprocess.run(
        [
            "snakemake",
            "-s",
            "workflow/Snakefile",
            "--configfile",
            str(config),
            "--cores",
            "1",
            "--dry-run",
            "--printshellcmds",
        ],
        cwd=ROOT / "bench/elja",
        env=_snakemake_env(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )

    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert f"benchmark: {results}/d016/map_scg/np1/trial1/benchmark.tsv" in output


def test_baker05_np_parity_reproducer_fans_out_ranks(tmp_path):
    if shutil.which("snakemake") is None:
        pytest.skip("snakemake is not installed")

    proc = subprocess.run(
        [
            "snakemake",
            "-s",
            "workflow/Snakefile",
            "--configfile",
            "examples/baker05_np_parity/config.yaml",
            "--cores",
            "1",
            "--dry-run",
            "--printshellcmds",
        ],
        cwd=ROOT / "bench/elja",
        env=_snakemake_env(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )

    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "Job stats:" in output
    assert "run_one_trial            3" in output
    for ranks in (1, 2, 6):
        assert (
            "results/repro_baker05_np_parity/"
            "baker_gp_oci_oie_05_cyclopropyl/"
            f"map_scg_hssvd_nonorm/np{ranks}/trial1/run.json" in output
        )
        assert f"--ranks {ranks}" in output
    assert "--bin-name gprn" in output
    assert "--use-mmf true" in output
    assert "--sidpp-geodesic true" in output


def test_paper_reproducer_front_door_fans_out_full_campaign(tmp_path):
    if shutil.which("snakemake") is None:
        pytest.skip("snakemake is not installed")

    proc = subprocess.run(
        [
            "snakemake",
            "-s",
            "workflow/Snakefile",
            "all",
            "--configfile",
            "config/paper_campaign.yaml",
            "--cores",
            "1",
            "--dry-run",
            "--printshellcmds",
        ],
        cwd=ROOT / "bench/repro",
        env=_snakemake_env(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )

    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "run_one_trial          548" in output
    assert "../repro/results/paper_hssvd_full_oie_np16" in output
    assert "baker_gp_oie_01_hcn/map_scg_hssvd_nonorm/np16/trial1/run.json" in output
    assert (
        "baker_gp_oci_oie_25_hcnh2/map_scg_hssvd_nonorm/np16/trial1/run.json" in output
    )
    assert "hermes_singlet_000/map_scg_hssvd_nonorm/np16/trial1/run.json" in output
    assert "hermes_doublet_234/map_scg_hssvd_nonorm/np16/trial1/run.json" in output
    assert "--displacement-root" not in output


def test_paper_campaign_keeps_baker_science_and_eon_free_hermes():
    paper = yaml.safe_load(
        (ROOT / "bench/repro/config/paper_campaign.yaml").read_text()
    )
    flux = yaml.safe_load((ROOT / "bench/repro/config/flux_in_slurm.yaml").read_text())
    readme = (ROOT / "bench/repro/README.org").read_text()
    baker = paper["generated_baker_systems"]
    hermes = paper["generated_hermes_systems"]
    assert paper["hermes_displacement_root"] == ""
    assert "baseline_csv" not in hermes
    assert "fallback_baseline_csv" not in hermes
    assert baker["nimages"] == 18
    assert baker["converged_force"] == 0.0514221
    assert baker["model"] == "bench_data/petmad/pet-mad-s-v1.5.0.pt"
    assert baker["potential"] == "metatomic"
    assert hermes["spin_counts"] == {"singlet": 265, "doublet": 235}
    assert hermes["potential"] == "metatomic"
    assert hermes["model"] == "bench_data/petmad/pet-mad-s-v1.5.0.pt"
    assert set(flux) == {"resources"}
    assert flux["resources"]["default_runtime"] == 72000
    assert "sbatch_flux_in_slurm.sh" in readme
    assert "pixi run elja= is the older per-cell Slurm" in readme
    assert "JCTC 2025 SI" in readme
    assert "hermes_nwchem_arm.yaml" in readme

    history = _load_benchmark_history()
    cfg = {
        "systems": {},
        "generated_hermes_systems": hermes,
    }
    generated = history.materialize_generated_hermes_systems(cfg)
    assert len(generated) == 500
    assert "parity" not in cfg["systems"]["hermes_singlet_000"]
    assert "parity" not in cfg["systems"]["hermes_doublet_234"]


def test_paper_reproducer_prep_hermes_omits_eon_displacement_root(tmp_path):
    if shutil.which("snakemake") is None:
        pytest.skip("snakemake is not installed")

    hermes_zip = tmp_path / "sella_si_data.zip"
    hermes_zip.write_bytes(b"zip placeholder")

    proc = subprocess.run(
        [
            "snakemake",
            "-s",
            "workflow/Snakefile",
            "prep_hermes_all",
            "--configfile",
            "config/paper_campaign.yaml",
            "--config",
            f"hermes_zip={hermes_zip}",
            "--cores",
            "1",
            "--dry-run",
            "--printshellcmds",
        ],
        cwd=ROOT / "bench/repro",
        env=_snakemake_env(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )

    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "make_hermes_inputs.py" in output
    assert "--displacement-root" not in output
    assert f"--hermes-zip {hermes_zip}" in output


def test_paper_reproducer_scaling_front_door_fans_out_representatives(tmp_path):
    if shutil.which("snakemake") is None:
        pytest.skip("snakemake is not installed")

    proc = subprocess.run(
        [
            "snakemake",
            "-s",
            "workflow/Snakefile",
            "all",
            "--configfile",
            "config/scaling_representatives.yaml",
            "--cores",
            "1",
            "--dry-run",
            "--printshellcmds",
        ],
        cwd=ROOT / "bench/repro",
        env=_snakemake_env(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )

    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "run_one_trial           40" in output
    for ranks in (1, 2, 4, 8, 16):
        assert (
            f"baker_gp_oie_01_hcn/map_scg_hssvd_nonorm/np{ranks}/trial1/run.json"
            in output
        )
        assert (
            f"hermes_doublet_001/map_scg_hssvd_nonorm/np{ranks}/trial1/run.json"
            in output
        )


def test_paper_reproducer_baker05_smoke_front_door_fans_out_two_cells(tmp_path):
    if shutil.which("snakemake") is None:
        pytest.skip("snakemake is not installed")

    proc = subprocess.run(
        [
            "snakemake",
            "-s",
            "workflow/Snakefile",
            "all",
            "--configfile",
            "config/baker05_np1_smoke.yaml",
            "--cores",
            "1",
            "--dry-run",
            "--printshellcmds",
        ],
        cwd=ROOT / "bench/repro",
        env=_snakemake_env(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )

    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "run_one_trial            2" in output
    assert "../repro/results/baker05_np1_smoke" in output
    assert (
        "baker_gp_oie_05_cyclopropyl/map_scg_hssvd_nonorm/np1/trial1/run.json" in output
    )
    assert (
        "baker_gp_oci_oie_05_cyclopropyl/map_scg_hssvd_nonorm/np1/trial1/run.json"
        in output
    )
    assert f"--repo {ROOT}" in output


def test_paper_reproducer_archive_front_door_includes_summary_history_and_archive(
    tmp_path,
):
    if shutil.which("snakemake") is None:
        pytest.skip("snakemake is not installed")

    proc = subprocess.run(
        [
            "snakemake",
            "-s",
            "workflow/Snakefile",
            "repro_archive",
            "--configfile",
            "config/baker05_np1_smoke.yaml",
            "--cores",
            "1",
            "--dry-run",
            "--printshellcmds",
        ],
        cwd=ROOT / "bench/repro",
        env=_snakemake_env(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )

    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "run_one_trial            2" in output
    assert "aggregate_summary" in output
    assert "repro_history" in output
    assert "repro_archive" in output
    assert "../repro/results/baker05_np1_smoke/benchmark_history.csv" in output
    assert "../repro/results/baker05_np1_smoke/repro_archive.tar.xz" in output


def test_baker05_np_parity_prep_uses_nebmmf_label(tmp_path):
    if shutil.which("snakemake") is None:
        pytest.skip("snakemake is not installed")

    root = tmp_path / "nebmmf_repro/eonRuns/resources/icFSM/baker"
    source = root / "05_cyclopropyl/initial"
    source.mkdir(parents=True)
    (source / "ipath_000.con").write_text("reactant\n")
    (source / "ipath_001.con").write_text("product\n")

    proc = subprocess.run(
        [
            "snakemake",
            "-s",
            "workflow/Snakefile",
            "--configfile",
            "examples/baker05_np_parity/config.yaml",
            "--cores",
            "1",
            "--dry-run",
            "prep_baker_all",
            "--printshellcmds",
            "--config",
            f"nebmmf_repro_root={root}",
            # The repository ships staged endpoints under bench_data; an
            # empty fixtures directory makes the dry run stage them again.
            f"baker_fixtures_dir={tmp_path / 'fixtures'}",
        ],
        cwd=ROOT / "bench/elja",
        env=_snakemake_env(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )

    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert f"{root}/05_cyclopropyl/initial/ipath_000.con" in output
    assert "gp_oci_oie_05_cyclopropyl/initial/ipath_000.con" not in output


def test_suite_slots_distinguish_dimer_and_neb_jobs():
    history = _load_benchmark_history()
    cfg = {
        "systems": {
            "baker_02_hcch": {"kind": "neb"},
            "hermes_singlet_000": {"kind": "dimer"},
        }
    }

    assert history.suite_slot(cfg, "baker_02_hcch", "neb") == 1
    assert history.suite_slot(cfg, "baker_02_hcch", "dimer") == 0
    assert history.suite_slot(cfg, "hermes_singlet_000", "dimer") == 1
    assert history.suite_slot(cfg, "hermes_singlet_000", "neb") == 0


def test_run_one_trial_tracks_newer_binary_as_input(tmp_path):
    if shutil.which("snakemake") is None:
        pytest.skip("snakemake is not installed")

    repo = tmp_path / "repo"
    build = repo / "build"
    build.mkdir(parents=True)
    binary = build / "gprd"
    binary.write_text("#!/usr/bin/env bash\nexit 0\n")
    binary.chmod(0o755)

    trial_dir = tmp_path / "results/d016/map_scg/np1/trial1"
    trial_dir.mkdir(parents=True)
    run_log = trial_dir / "run.log"
    run_json = trial_dir / "run.json"
    run_log.write_text("old log\n")
    run_json.write_text('{"rc": 0}\n')

    output_mtime = (
        max(
            time.time(),
            (ROOT / "bench/elja/workflow/scripts/run_one.sh").stat().st_mtime,
        )
        + 60
    )
    binary_mtime = output_mtime + 60
    os.utime(run_log, (output_mtime, output_mtime))
    os.utime(run_json, (output_mtime, output_mtime))
    os.utime(binary, (binary_mtime, binary_mtime))

    config = tmp_path / "config.yaml"
    config.write_text(
        f"""
configs:
  map_scg:
    uncertainty_mode: map
    hyperparameter_mode: scg
    flags: []
paths:
  repo: "{repo}"
  build_dir: "build"
  results: "{tmp_path / "results"}"
  pixi_env: scalapack
ranks: [1]
trials: 1
restrict_configs: [map_scg]
restrict_systems: [d016]
systems:
  d016:
    kind: dimer
    pos: pos.con
    orient: direction.dat
    config_bin: params.bin
    potential: metatomic
    model: model.pt
resources:
  default_runtime: 90
  default_mem_mb: 120000
"""
    )

    proc = subprocess.run(
        [
            "snakemake",
            "-s",
            "workflow/Snakefile",
            "--configfile",
            str(config),
            "--cores",
            "1",
            "--dry-run",
            str(run_json),
            "--rerun-triggers",
            "mtime",
        ],
        cwd=ROOT / "bench/elja",
        env=_snakemake_env(tmp_path),
        text=True,
        capture_output=True,
        check=False,
    )

    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "rule run_one_trial" in output


def test_run_one_uses_srun_inside_slurm_allocation(tmp_path):
    repo = tmp_path / "repo"
    env_bin = repo / ".pixi/envs/scalapack/bin"
    build = repo / "build"
    env_bin.mkdir(parents=True)
    build.mkdir()
    (repo / "pixi.toml").write_text("[workspace]\n")

    marker = tmp_path / "srun.used"
    (env_bin / "srun").write_text(
        f"""#!/usr/bin/env bash
echo used > {marker}
while [[ "$1" == --* ]]; do
  case "$1" in
    --nodes=*|--ntasks=*|--cpus-per-task=*|--export=*) shift ;;
    --nodes|--ntasks|--cpus-per-task|--export) shift 2 ;;
    *) shift ;;
  esac
done
exec "$@"
"""
    )
    (env_bin / "mpirun").write_text("#!/usr/bin/env bash\nexit 99\n")
    (build / "gprd").write_text(
        """#!/usr/bin/env bash
echo "Final convergence obtained after 1 relaxation phases (total number of image evaluations: 1)."
echo "Elapsed time: 0.1s"
echo "-1.0"
"""
    )
    for path in (env_bin / "srun", env_bin / "mpirun", build / "gprd"):
        path.chmod(0o755)

    out = tmp_path / "out"
    proc = subprocess.run(
        [
            "bash",
            str(ROOT / "bench/elja/workflow/scripts/run_one.sh"),
            "--repo",
            str(repo),
            "--build-dir",
            "build",
            "--pixi-env",
            "scalapack",
            "--bin-name",
            "gprd",
            "--ranks",
            "2",
            "--system",
            "fake",
            "--cfg",
            "fake",
            "--trial",
            "1",
            "--log",
            str(out / "run.log"),
            "--json",
            str(out / "run.json"),
            "--sys-args",
            "--unused",
            "--cfg-flags",
            "--unused",
        ],
        env={**os.environ, "SLURM_JOB_ID": "1"},
        text=True,
        capture_output=True,
        check=False,
    )

    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert marker.read_text().strip() == "used"
    assert '"evals":1' in (out / "run.json").read_text()
