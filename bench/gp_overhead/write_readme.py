#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def pooled_row(rows: list[dict[str, str]]) -> dict[str, str]:
    for row in rows:
        if row.get("cell") == "__pooled__":
            return row
    raise ValueError("missing pooled row (__pooled__)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("bench/gp_overhead/results"))
    args = ap.parse_args()

    results = args.results.resolve()
    summary = json.loads((results / "acceptance_summary.json").read_text())
    rows = read_csv(results / "verdict_table.csv")
    pooled = pooled_row(rows)
    metadata_rows = read_csv(results / "run_metadata.csv")
    metadata = {row["key"]: row["value"] for row in metadata_rows}

    readme = []
    readme.append("# GP overhead benchmark results")
    readme.append("")
    readme.append("## Run identity")
    readme.append("")
    readme.append(f"- benchmark SHA: `{summary['base_sha']}`")
    readme.append(
        f"- Zenodo archive SHA-256: `{metadata.get('zenodo_archive_sha256', '')}`"
    )
    readme.append(
        "- UMA checkpoint SHA-256: "
        "`07068e9c76702ca173d13155095f2117c1b327ec228557e64cd2709c777b824a`"
    )
    readme.append(
        f"- canonical argv SHA-256: `{metadata.get('canonical_argv_sha256', '')}`"
    )
    readme.append(f"- CPU model: `{metadata.get('cpu_model', '')}`")
    readme.append(f"- C++ compiler: `{metadata.get('compiler_cxx', '')}`")
    readme.append(f"- BLAS/LAPACK links: `{metadata.get('blas_lapack_links', '')}`")
    readme.append("")
    readme.append("## Control gate")
    readme.append("")
    readme.append(
        "- required line: `cells 44/44 calls 1881/1881 differing 0`"
    )
    readme.append(f"- observed gate pass: `{summary['control_gate_ok']}`")
    readme.append(
        f"- Grignard control timeout observed: `{summary['grignard_control_timeout']}`"
    )
    readme.append(f"- mismatch explanation: {summary['control_mismatch_explanation']}")
    readme.append("")
    readme.append("## Acceptance criteria verdict")
    readme.append("")
    readme.append(
        f"- final acceptance verdict: `{summary['acceptance_pass']}`"
    )
    readme.append(
        "- wall criterion pass: "
        f"`{summary['wall_criterion']['passes']}` "
        f"(median base-optin search delta = "
        f"{summary['wall_criterion']['median_base_minus_optin_search_s']:.6g}s; "
        f"default range = {summary['wall_criterion']['default_range_s']:.6g}s; "
        f"optin range = {summary['wall_criterion']['optin_range_s']:.6g}s)"
    )
    readme.append(
        f"- saddle criterion pass: `{summary['saddle_criterion']['passes']}` "
        f"({summary['saddle_criterion']['optin_successes']}/264)"
    )
    readme.append(
        f"- certificate criterion pass: `{summary['certificate_criterion']['passes']}`"
    )
    readme.append(
        f"- calls criterion pass: `{summary['calls_criterion']['passes']}` "
        f"(default total = {summary['default_total_calls']}, "
        f"opt-in total = {summary['optin_total_calls']})"
    )
    readme.append(
        "- timeout/crash/missing-artifact criterion pass: "
        f"`{summary['timeout_substitution_criterion']['passes']}`"
    )
    readme.append("")
    readme.append("## Pooled statistical tests")
    readme.append("")
    readme.append("| Quantity | Default median | Opt-in median | Test | p-value |")
    readme.append("|---|---:|---:|---|---:|")
    readme.append(
        "| success | "
        f"{pooled['default_success']}/{pooled['default_n']} | "
        f"{pooled['optin_success']}/{pooled['optin_n']} | "
        "Fisher two-sided | "
        f"{float(pooled['fisher_p_success']):.6g} |"
    )
    for metric, label in (
        ("calls", "force calls"),
        ("gp_phase_s", "GP phase time (s)"),
        ("oracle_s", "potential/oracle time (s)"),
        ("wall_s", "wall time (s)"),
    ):
        readme.append(
            f"| {label} | "
            f"{float(pooled[f'default_median_{metric}']):.6g} | "
            f"{float(pooled[f'optin_median_{metric}']):.6g} | "
            "Mann-Whitney (tie-corrected, two-sided) | "
            f"{float(pooled[f'mwu_p_{metric}']):.6g} |"
        )
    readme.append("")
    readme.append(
        "Per-cell test rows and U statistics are in `verdict_table.csv`; "
        "all run records are in `records/*.csv`."
    )
    readme.append("")

    (results / "README.md").write_text("\n".join(readme))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
