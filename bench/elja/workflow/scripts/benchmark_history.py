#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["pyyaml>=6"]
# ///
"""Build a unified benchmark-history ledger from Elja fixtures.

The ledger joins fixture metadata with any available summary.csv files. Config
files carry the interpretation fields, while summary.csv carries measured
status and timing. This keeps dominated, screened, and retained arms visible
even when a focused Snakemake summary only reports one fixture at a time.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

WORKFLOW_DIR = Path(__file__).resolve().parents[1]
if str(WORKFLOW_DIR) not in sys.path:
    sys.path.insert(0, str(WORKFLOW_DIR))

from materialize_systems import (  # noqa: E402
    materialize_generated_baker_systems,
    materialize_generated_hermes_systems,
    suite_slot as suite_slot,
)


DOI_RE = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.IGNORECASE)
PHASE_WALL_COLS = (
    "accurate_wall_s",
    "gp_optimize_wall_s",
    "gp_fixed_theta_refresh_wall_s",
    "gp_predict_wall_s",
    "gp_mean_wall_s",
    "gp_variance_wall_s",
    "gp_mode_wall_s",
    "other_control_wall_s",
)
PHASE_CALL_COLS = (
    "accurate_calls",
    "gp_optimize_calls",
    "gp_fixed_theta_refresh_calls",
    "gp_predict_calls",
    "gp_mean_calls",
    "gp_variance_calls",
    "gp_mode_calls",
)
HISTORY_KEY_COLS = (
    "suite",
    "config_file",
    "results_dir",
    "system",
    "ranks",
    "config",
)
HISTORY_LOOSE_KEY_COLS = (
    "suite",
    "config_file",
    "results_dir",
    "config",
)
HISTORY_PLAN_KEY_COLS = (
    "suite",
    "config_file",
    "config",
)
HISTORY_META_COLS = (
    "decision",
    "decision_reason",
    "supplement",
    "provenance",
    "notes",
    "dois",
)
HISTORY_MEASURED_COLS = (
    "n_trials",
    "accepted_trials",
    "screened_trials",
    "failed_trials",
    "wall_mean_s",
    "evals_mean",
    "accurate_calls_mean",
    "accurate_wall_mean_s",
    "gp_optimize_wall_mean_s",
    "gp_fixed_theta_refresh_wall_mean_s",
    "gp_predict_wall_mean_s",
    "gp_mean_wall_mean_s",
    "gp_variance_wall_mean_s",
    "gp_mode_wall_mean_s",
    "other_control_wall_mean_s",
    "gp_optimize_calls_mean",
    "gp_fixed_theta_refresh_calls_mean",
    "gp_predict_calls_mean",
    "gp_mean_calls_mean",
    "gp_variance_calls_mean",
    "gp_mode_calls_mean",
    "endpoint_eV",
    "parity_reason",
)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open() as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a YAML mapping")
    return data


def relpath_from(base: Path, path: Path) -> str:
    return os.path.relpath(path.resolve(), base.resolve())


def suite_name(bench_dir: Path, config_path: Path) -> str:
    bench_dir = bench_dir.resolve()
    config_path = config_path.resolve()
    if config_path == (bench_dir / "config/config.yaml").resolve():
        return "base"
    try:
        rel = config_path.relative_to(bench_dir)
    except ValueError:
        try:
            rel = config_path.relative_to(bench_dir.parent)
        except ValueError:
            rel = Path(relpath_from(bench_dir, config_path))
    if rel == Path("config/config.yaml"):
        return "base"
    if rel.name == "config.yaml":
        return str(rel.parent).replace("/", ":")
    return str(rel).replace("/", ":")


def resolve_config_paths(
    bench_dir: Path, config_paths: list[Path] | None
) -> list[Path]:
    if config_paths is None:
        base_path = bench_dir / "config/config.yaml"
        return [base_path] + sorted((bench_dir / "examples").glob("*/config.yaml"))
    resolved = []
    for path in config_paths:
        resolved.append(path if path.is_absolute() else bench_dir / path)
    return resolved


def resolve_bench_path(bench_dir: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else bench_dir / path


def float_or_none(value: Any) -> float | None:
    if value in (None, "", "NA"):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def int_or_none(value: Any) -> int | None:
    f = float_or_none(value)
    if f is None:
        return None
    return int(f)


def history_value(value: Any) -> bool:
    return value not in (None, "")


def history_row_key(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(str(row.get(col, "")) for col in HISTORY_KEY_COLS)


def history_loose_row_key(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(str(row.get(col, "")) for col in HISTORY_LOOSE_KEY_COLS)


def history_plan_row_key(row: dict[str, Any]) -> tuple[str, ...]:
    return tuple(str(row.get(col, "")) for col in HISTORY_PLAN_KEY_COLS)


def row_has_measured_summary(row: dict[str, Any]) -> bool:
    return any(
        history_value(row.get(col))
        for col in ("accepted_trials", "screened_trials", "failed_trials")
    )


def load_prior_history_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def merge_prior_history_rows(
    rows: list[dict[str, Any]], prior_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    prior_by_key = {history_row_key(row): row for row in prior_rows}
    prior_by_loose_key: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for prior in prior_rows:
        prior_by_loose_key[history_loose_row_key(prior)].append(prior)
    current_loose_keys = {history_loose_row_key(row) for row in rows}
    current_plan_keys = {history_plan_row_key(row) for row in rows}

    emitted_keys: set[tuple[str, ...]] = set()
    emitted_loose_keys: set[tuple[str, ...]] = set()
    merged_rows: list[dict[str, Any]] = []

    for row in rows:
        key = history_row_key(row)
        prior = prior_by_key.get(key)
        if (
            prior is None
            and not row_has_measured_summary(row)
            and not row.get("_history_explicit")
        ):
            loose_key = history_loose_row_key(row)
            loose_prior = prior_by_loose_key.get(loose_key, [])
            if loose_prior:
                if loose_key not in emitted_loose_keys:
                    merged_rows.extend(loose_prior)
                    emitted_loose_keys.add(loose_key)
                    emitted_keys.update(history_row_key(item) for item in loose_prior)
                continue

        emitted_keys.add(key)
        if prior is None:
            merged_rows.append(row)
            continue

        merged = dict(row)
        if not row.get("_history_explicit"):
            for col in HISTORY_META_COLS:
                if history_value(prior.get(col)):
                    merged[col] = prior[col]

        if not row_has_measured_summary(row):
            for col in HISTORY_MEASURED_COLS:
                if history_value(prior.get(col)):
                    merged[col] = prior[col]
        else:
            for col in HISTORY_MEASURED_COLS:
                if not history_value(merged.get(col)) and history_value(prior.get(col)):
                    merged[col] = prior[col]

        merged_rows.append(merged)

    for prior in prior_rows:
        if history_row_key(prior) in emitted_keys:
            continue
        if history_loose_row_key(
            prior
        ) in current_loose_keys and not row_has_measured_summary(prior):
            continue
        if history_plan_row_key(
            prior
        ) in current_plan_keys and not row_has_measured_summary(prior):
            continue
        if history_row_key(prior) not in emitted_keys:
            merged_rows.append(prior)

    return merged_rows


def load_summary(summary_path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    if not summary_path.exists():
        return {}

    groups: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    with summary_path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            cfg = row.get("config") or ""
            system = row.get("system") or ""
            ranks = int_or_none(row.get("ranks"))
            if not cfg or not system or ranks is None:
                continue
            groups[(system, cfg, ranks)].append(row)

    out: dict[tuple[str, str, int], dict[str, Any]] = {}
    for key, rows in groups.items():
        accepted_rows = [r for r in rows if (int_or_none(r.get("rc")) or 0) == 0]
        screened_rows = [r for r in rows if int_or_none(r.get("rc")) == 125]
        failed_rows = [
            r for r in rows if (int_or_none(r.get("rc")) or 0) not in (0, 125)
        ]

        def avg(col: str, src: list[dict[str, Any]]) -> float | None:
            vals = [float_or_none(r.get(col)) for r in src]
            vals = [v for v in vals if v is not None]
            return mean(vals) if vals else None

        parity_reason = ""
        for r in screened_rows:
            if r.get("parity_reason"):
                parity_reason = r["parity_reason"]
                break

        measured = {
            "n_trials": len(rows),
            "accepted_trials": len(accepted_rows),
            "screened_trials": len(screened_rows),
            "failed_trials": len(failed_rows),
            "wall_mean_s": avg("wall_internal_s", accepted_rows),
            "evals_mean": avg("evals", accepted_rows),
            "accurate_calls_mean": avg("accurate_calls", accepted_rows),
        }
        for col in PHASE_WALL_COLS:
            measured[f"{col.removesuffix('_s')}_mean_s"] = avg(col, accepted_rows)
        for col in PHASE_CALL_COLS:
            measured[f"{col}_mean"] = avg(col, accepted_rows)
        measured["endpoint_eV"] = avg("endpoint_eV", accepted_rows)
        measured["parity_reason"] = parity_reason
        out[key] = measured
    return out


def history_metadata(
    cfg: dict[str, Any], cfg_name: str, cfg_spec: dict[str, Any]
) -> dict[str, Any]:
    top = cfg.get("history", {})
    top_meta = top.get(cfg_name, {}) if isinstance(top, dict) else {}
    nested_meta = cfg_spec.get("history", {}) if isinstance(cfg_spec, dict) else {}
    meta: dict[str, Any] = {}
    if isinstance(top_meta, dict):
        meta.update(top_meta)
    if isinstance(nested_meta, dict):
        meta.update(nested_meta)
    return meta


def fmt(value: Any, digits: int = 3) -> str:
    if value is None or value == "":
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def summarize_list_cell(value: Any, limit: int = 3) -> str:
    text = str(value or "")
    parts = [p for p in text.split(",") if p]
    if len(parts) <= limit:
        return text
    return ", ".join(parts[:limit]) + f", ... ({len(parts)})"


def trial_cell(row: dict[str, Any]) -> str:
    accepted = row.get("accepted_trials")
    screened = row.get("screened_trials")
    failed = row.get("failed_trials")
    n_trials = row.get("n_trials")
    if accepted == "" and screened == "" and failed == "":
        return f"planned {n_trials}" if n_trials != "" else ""
    return f"{accepted}/{screened}/{failed}/{n_trials}"


def collect_rows(
    bench_dir: Path, config_paths: list[Path] | None = None
) -> list[dict[str, Any]]:
    base_path = bench_dir / "config/config.yaml"
    base_cfg = load_yaml(base_path)
    selected_config_paths = resolve_config_paths(bench_dir, config_paths)
    rows: list[dict[str, Any]] = []

    for cfg_path in selected_config_paths:
        cfg_path = cfg_path.resolve()
        cfg = (
            base_cfg
            if cfg_path == base_path.resolve()
            else deep_merge(base_cfg, load_yaml(cfg_path))
        )
        materialize_generated_baker_systems(cfg)
        materialize_generated_hermes_systems(cfg)

        suite = suite_name(bench_dir, cfg_path)
        results_dir = resolve_bench_path(
            bench_dir, cfg.get("paths", {}).get("results", "results")
        )
        summary = load_summary(results_dir / "summary.csv")
        systems = cfg.get("systems", {})
        configs = cfg.get("configs", {})
        keep_systems = list(cfg.get("restrict_systems") or systems.keys())
        keep_configs = list(cfg.get("restrict_configs") or configs.keys())
        ranks = list(cfg.get("ranks") or [])
        trials = int(cfg.get("trials", 0) or 0)

        for cfg_name in keep_configs:
            cfg_spec = configs.get(cfg_name, {})
            if not isinstance(cfg_spec, dict):
                cfg_spec = {}
            meta = history_metadata(cfg, cfg_name, cfg_spec)
            notes = str(cfg_spec.get("notes", ""))
            decision = str(meta.get("decision", "record"))
            reason = str(meta.get("reason", ""))
            supplement = bool(meta.get("supplement", False))
            provenance = str(meta.get("provenance", ""))
            doi_text = " ".join(
                str(part)
                for part in [
                    notes,
                    reason,
                    provenance,
                    " ".join(str(x) for x in meta.get("references", []) or []),
                ]
            )
            dois = sorted(
                set(m.group(0).rstrip(".,;") for m in DOI_RE.finditer(doi_text))
            )
            flags = " ".join(str(x) for x in cfg_spec.get("flags", []) or [])

            emitted = False
            for system in keep_systems:
                for rank in ranks:
                    measured = summary.get((system, cfg_name, int(rank)))
                    if measured is None:
                        continue
                    row = {
                        "suite": suite,
                        "config_file": relpath_from(bench_dir, cfg_path),
                        "results_dir": relpath_from(bench_dir, results_dir),
                        "system": system,
                        "ranks": int(rank),
                        "config": cfg_name,
                        "uncertainty_mode": cfg_spec.get("uncertainty_mode", ""),
                        "hyperparameter_mode": cfg_spec.get("hyperparameter_mode", ""),
                        "flags": flags,
                        "decision": decision,
                        "decision_reason": reason,
                        "supplement": int(supplement),
                        "provenance": provenance,
                        "notes": notes,
                        "dois": " ".join(dois),
                        "_history_explicit": bool(meta),
                    }
                    row.update(measured)
                    rows.append(row)
                    emitted = True

            if not emitted:
                rows.append(
                    {
                        "suite": suite,
                        "config_file": relpath_from(bench_dir, cfg_path),
                        "results_dir": relpath_from(bench_dir, results_dir),
                        "system": ",".join(str(s) for s in keep_systems),
                        "ranks": ",".join(str(r) for r in ranks),
                        "config": cfg_name,
                        "uncertainty_mode": cfg_spec.get("uncertainty_mode", ""),
                        "hyperparameter_mode": cfg_spec.get("hyperparameter_mode", ""),
                        "flags": flags,
                        "decision": decision,
                        "decision_reason": reason,
                        "supplement": int(supplement),
                        "provenance": provenance,
                        "notes": notes,
                        "dois": " ".join(dois),
                        "_history_explicit": bool(meta),
                        "n_trials": trials,
                        "accepted_trials": "",
                        "screened_trials": "",
                        "failed_trials": "",
                        "wall_mean_s": "",
                        "evals_mean": "",
                        "accurate_calls_mean": "",
                        "accurate_wall_mean_s": "",
                        "gp_optimize_wall_mean_s": "",
                        "gp_fixed_theta_refresh_wall_mean_s": "",
                        "gp_predict_wall_mean_s": "",
                        "gp_mean_wall_mean_s": "",
                        "gp_variance_wall_mean_s": "",
                        "gp_mode_wall_mean_s": "",
                        "other_control_wall_mean_s": "",
                        "gp_optimize_calls_mean": "",
                        "gp_fixed_theta_refresh_calls_mean": "",
                        "gp_predict_calls_mean": "",
                        "gp_mean_calls_mean": "",
                        "gp_variance_calls_mean": "",
                        "gp_mode_calls_mean": "",
                        "endpoint_eV": "",
                        "parity_reason": "",
                    }
                )

    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "suite",
        "config_file",
        "results_dir",
        "system",
        "ranks",
        "config",
        "uncertainty_mode",
        "hyperparameter_mode",
        "decision",
        "decision_reason",
        "supplement",
        "n_trials",
        "accepted_trials",
        "screened_trials",
        "failed_trials",
        "wall_mean_s",
        "evals_mean",
        "accurate_calls_mean",
        "accurate_wall_mean_s",
        "gp_optimize_wall_mean_s",
        "gp_fixed_theta_refresh_wall_mean_s",
        "gp_predict_wall_mean_s",
        "gp_mean_wall_mean_s",
        "gp_variance_wall_mean_s",
        "gp_mode_wall_mean_s",
        "other_control_wall_mean_s",
        "gp_optimize_calls_mean",
        "gp_fixed_theta_refresh_calls_mean",
        "gp_predict_calls_mean",
        "gp_mean_calls_mean",
        "gp_variance_calls_mean",
        "gp_mode_calls_mean",
        "endpoint_eV",
        "parity_reason",
        "dois",
        "provenance",
        "notes",
        "flags",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})


def load_profile_rows(bench_dir: Path) -> list[dict[str, str]]:
    profile_path = bench_dir / "profile_history.csv"
    if not profile_path.exists():
        return []
    with profile_path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def write_org(
    path: Path, rows: list[dict[str, Any]], profile_rows: list[dict[str, str]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "#+TITLE: Elja Benchmark History",
        "#+OPTIONS: toc:nil num:nil",
        "",
        "This ledger joins benchmark fixture metadata with any available "
        "=summary.csv= measurements. The =decision= column records whether an "
        "arm is retained, screened by the parity guard, dominated, or included "
        "as a literature-motivated probe.",
        "",
        "* Supplement Table",
        "| suite | system | np | config | decision | trials | wall_s | petmad_s | gp_opt_s | gp_pred_s | gp_mode_s | other_s | evals | accurate_calls | endpoint_eV | reason |",
        "|-",
    ]
    for row in rows:
        system = str(row.get("system", ""))
        reason = str(
            row.get("decision_reason")
            or row.get("parity_reason")
            or row.get("notes")
            or ""
        )
        lines.append(
            "| {suite} | {system} | {ranks} | ={config}= | {decision} | "
            "{trials} | {wall} | {petmad} | {gp_opt} | {gp_pred} | {gp_mode} | {other} | "
            "{evals} | {accurate} | {endpoint} | {reason} |".format(
                suite=row.get("suite", ""),
                system=summarize_list_cell(system),
                ranks=summarize_list_cell(row.get("ranks", "")),
                config=row.get("config", ""),
                decision=row.get("decision", ""),
                trials=trial_cell(row),
                wall=fmt(row.get("wall_mean_s")),
                petmad=fmt(row.get("accurate_wall_mean_s")),
                gp_opt=fmt(row.get("gp_optimize_wall_mean_s")),
                gp_pred=fmt(row.get("gp_predict_wall_mean_s")),
                gp_mode=fmt(row.get("gp_mode_wall_mean_s")),
                other=fmt(row.get("other_control_wall_mean_s")),
                evals=fmt(row.get("evals_mean"), 1),
                accurate=fmt(row.get("accurate_calls_mean"), 1),
                endpoint=fmt(row.get("endpoint_eV"), 5),
                reason=reason.replace("|", "/"),
            )
        )

    doi_map: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        for doi in str(row.get("dois", "")).split():
            doi_map[doi].add(str(row.get("config", "")))
    if doi_map:
        lines.extend(["", "* DOI Anchors"])
        for doi in sorted(doi_map):
            configs = ", ".join(sorted(c for c in doi_map[doi] if c))
            lines.append(f"- doi:{doi} :: {configs}")

    if profile_rows:
        lines.extend(
            [
                "",
                "* Profile Table",
                "| profile | mode | n_configs | reps | Ir | D1mr | DLmr | decision | reason |",
                "|-",
            ]
        )
        for row in profile_rows:
            lines.append(
                "| {profile} | ={mode}= | {n_configs} | {reps} | {ir} | "
                "{d1mr} | {dlmr} | {decision} | {reason} |".format(
                    profile=row.get("profile", ""),
                    mode=row.get("mode", ""),
                    n_configs=row.get("n_configs", ""),
                    reps=row.get("reps", ""),
                    ir=row.get("Ir", ""),
                    d1mr=row.get("D1mr", ""),
                    dlmr=row.get("DLmr", ""),
                    decision=row.get("decision", ""),
                    reason=(row.get("reason", "") or "").replace("|", "/"),
                )
            )

    lines.extend(
        [
            "",
            "* Rebuild",
            "#+begin_src bash",
            "cd bench/elja",
            "uv run --script workflow/scripts/benchmark_history.py --output benchmark_history.org --csv benchmark_history.csv",
            "#+end_src",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bench-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="bench/elja directory",
    )
    parser.add_argument("--output", type=Path, default=Path("benchmark_history.org"))
    parser.add_argument("--csv", type=Path, default=Path("benchmark_history.csv"))
    parser.add_argument(
        "--config-path",
        action="append",
        type=Path,
        dest="config_paths",
        help="benchmark config to collect; repeat for multiple explicit configs",
    )
    args = parser.parse_args()

    rows = collect_rows(args.bench_dir, args.config_paths)
    rows = merge_prior_history_rows(rows, load_prior_history_rows(args.csv))
    profile_rows = load_profile_rows(args.bench_dir)
    write_csv(args.csv, rows)
    write_org(args.output, rows, profile_rows)


if __name__ == "__main__":
    main()
