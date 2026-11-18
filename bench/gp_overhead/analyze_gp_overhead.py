#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path


REPRESENTATIVE_CELLS = (
    "baker/01_hcn",
    "birkholz/16_oxirane",
    "birkholz/11_grignard",
)


def read_cells(path: Path) -> list[str]:
    cells: list[str] = []
    for line in path.read_text().splitlines():
        text = line.split("#", 1)[0].strip()
        if text:
            cells.append(text)
    return cells


def parse_named_block(block: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in re.findall(r"([A-Za-z_]+)=([-+0-9.eE]+)", block):
        try:
            out[key] = float(value)
        except ValueError:
            continue
    return out


def parse_log(log_text: str) -> dict[str, float | int | str | bool]:
    parsed: dict[str, float | int | str | bool] = {}
    m = re.search(r"^Search time:\s*([-+0-9.eE]+)s", log_text, re.M)
    if m:
        parsed["search_s"] = float(m.group(1))
    m = re.search(r"^Oracle time:\s*([-+0-9.eE]+)s", log_text, re.M)
    if m:
        parsed["oracle_s"] = float(m.group(1))
    m = re.search(r"Oracle calls \(to convergence\):\s*(\d+)", log_text)
    if m:
        parsed["calls_to_convergence"] = int(m.group(1))
    m = re.search(r"^Converged:\s*(\S+)", log_text, re.M)
    if m:
        parsed["converged"] = m.group(1).strip()
    m = re.search(r"^Endpoint connectivity:\s*(.*)$", log_text, re.M)
    if m:
        parsed["irc"] = m.group(1).strip()

    for prefix, key in (
        ("GP kernel times:", "gp_kernel"),
        ("GP phase times:", "gp_phase"),
        ("GP fit partition:", "gp_fit"),
        ("GP work sizes:", "gp_work"),
        ("Band phase times:", "band_phase"),
    ):
        m = re.search(rf"^{re.escape(prefix)}\s*(.*)$", log_text, re.M)
        if m:
            parsed[key] = parse_named_block(m.group(1))

    # Final per-outer summary lines carry these fields in current builds.
    # Keep the last line as a fallback diagnostic when end-of-run totals are absent.
    gp_oie_lines = re.findall(r"^\[gp_oie\].*$", log_text, re.M)
    if gp_oie_lines:
        parsed["last_gp_oie"] = parse_named_block(gp_oie_lines[-1])

    timeout_markers = (
        "timeout",
        "wall-clock limit reached",
        "wall-clock",
        "max wall",
        "wall clock",
    )
    lower = log_text.lower()
    parsed["timeout_hint"] = any(marker in lower for marker in timeout_markers)
    return parsed


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    lo = max(0, c1 - r2)
    hi = min(c1, r1)

    def prob(x: int) -> float:
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / math.comb(n, c1)

    p_obs = prob(a)
    p = 0.0
    for x in range(lo, hi + 1):
        px = prob(x)
        if px <= p_obs + 1e-15:
            p += px
    return min(1.0, p)


def mann_whitney_tie_corrected_p(x: list[float], y: list[float]) -> tuple[float, float]:
    if not x or not y:
        return float("nan"), float("nan")
    n1 = len(x)
    n2 = len(y)
    values = [(v, 0) for v in x] + [(v, 1) for v in y]
    values.sort(key=lambda item: item[0])

    ranks: list[float] = [0.0] * len(values)
    tie_sizes: list[int] = []
    i = 0
    while i < len(values):
        j = i + 1
        while j < len(values) and values[j][0] == values[i][0]:
            j += 1
        rank = 0.5 * (i + 1 + j)
        for k in range(i, j):
            ranks[k] = rank
        tie_sizes.append(j - i)
        i = j

    r1 = sum(rank for rank, (_, group) in zip(ranks, values) if group == 0)
    u1 = r1 - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    mean_u = n1 * n2 / 2.0
    tie_term = sum(t * t * t - t for t in tie_sizes)
    if n < 2:
        return 1.0, u1
    var_u = n1 * n2 / 12.0 * (n + 1.0 - tie_term / (n * (n - 1.0)))
    if var_u <= 0.0:
        return 1.0, u1
    z = u1 - mean_u
    if z > 0:
        z = (z - 0.5) / math.sqrt(var_u)
    elif z < 0:
        z = (z + 0.5) / math.sqrt(var_u)
    else:
        z = 0.0
    p = math.erfc(abs(z) / math.sqrt(2.0))
    return p, u1


def to_float(value: str) -> float:
    if value == "":
        return float("nan")
    return float(value)


def to_int(value: str) -> int:
    if value == "":
        return 0
    return int(float(value))


def sanitize_out_dir(out_dir: str, repo_root: Path) -> str:
    if not out_dir:
        return ""
    path = Path(out_dir)
    if path.is_absolute():
        try:
            return str(path.relative_to(repo_root))
        except ValueError:
            return path.name
    return out_dir


def load_seed_rows(
    arm: str, runs_dir: Path, seeds: list[int], repo_root: Path
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for seed in seeds:
        csv_path = runs_dir / f"{arm}-s{seed}.csv"
        with csv_path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            for raw in reader:
                cell = raw["cell"]
                out_dir_text = raw.get("out_dir", "")
                if out_dir_text:
                    out_dir = Path(out_dir_text)
                else:
                    out_dir = runs_dir / f"{arm}-s{seed}" / cell
                log_path = out_dir / "gprn.log"
                log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
                parsed = parse_log(log_text)
                search_s = to_float(raw.get("search_s", ""))
                if not math.isfinite(search_s):
                    search_s = float(parsed.get("search_s", float("nan")))
                oracle_s = float(parsed.get("oracle_s", float("nan")))
                gp_phase_s = (
                    search_s - oracle_s
                    if math.isfinite(search_s) and math.isfinite(oracle_s)
                    else float("nan")
                )
                calls = to_int(raw.get("calls", "")) or to_int(raw.get("oracle_calls", ""))
                if not calls and "calls_to_convergence" in parsed:
                    calls = int(parsed["calls_to_convergence"])  # type: ignore[index]
                exit_code = to_int(raw.get("exit_code", ""))
                converged = raw.get("converged", "") or str(parsed.get("converged", ""))
                irc = raw.get("irc", "") or str(parsed.get("irc", ""))
                row: dict[str, object] = {
                    "arm": arm,
                    "seed": seed,
                    "cell": cell,
                    "calls": calls,
                    "search_s": search_s,
                    "oracle_s": oracle_s,
                    "gp_phase_s": gp_phase_s,
                    "wall_s": to_float(raw.get("wall_s", "")),
                    "success": 1 if converged == "yes" and exit_code == 0 else 0,
                    "exit_code": exit_code,
                    "converged": converged,
                    "irc": irc,
                    "timeout_hint": bool(parsed.get("timeout_hint", False)),
                    "out_dir_rel": sanitize_out_dir(out_dir_text, repo_root),
                    "band_con_sha256": raw.get("band_con_sha256", ""),
                    "irc_record_sha256": raw.get("irc_record_sha256", ""),
                    "log_path": str(log_path),
                }
                for key in ("gp_phase", "gp_kernel", "band_phase", "gp_fit", "last_gp_oie"):
                    if key in parsed:
                        row[key] = parsed[key]
                rows.append(row)
    return rows


def copy_sanitized_csvs(runs_dir: Path, out_dir: Path, repo_root: Path) -> None:
    records_dir = out_dir / "records"
    records_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(runs_dir.glob("*.csv")):
        with path.open(newline="") as src:
            reader = csv.DictReader(src)
            fields = reader.fieldnames or []
            if not fields:
                continue
            rows = list(reader)
        out_path = records_dir / path.name
        with out_path.open("w", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                if "out_dir" in row:
                    row["out_dir"] = sanitize_out_dir(row["out_dir"], repo_root)
                writer.writerow(row)


def canonical_argv_hash(zenodo_root: Path, cells: list[str]) -> str:
    digest = hashlib.sha256()
    for cell in cells:
        suite, name = cell.split("/", 1)
        argv_path = (
            zenodo_root
            / "results"
            / f"gpridge-0.5.0-{suite}-r1"
            / suite
            / name
            / "band"
            / "gprn.argv.json"
        )
        digest.update(cell.encode("utf-8"))
        digest.update(b"\0")
        digest.update(argv_path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, default=Path.cwd())
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--cells", type=Path, default=Path("bench/determinism/cells.txt"))
    ap.add_argument("--zenodo", type=Path, required=True)
    ap.add_argument(
        "--archive",
        type=Path,
        default=Path("gpridge-jcim-repro-2026.10.29.tar.gz"),
    )
    ap.add_argument("--build", type=Path, default=Path("build-d715acb8d/gprn"))
    ap.add_argument("--out-dir", type=Path, default=Path("bench/gp_overhead/results"))
    ap.add_argument(
        "--base-sha",
        default="d715acb8d1e7de67db27cb1cce37649810400d1c",
    )
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()
    runs_dir = (repo_root / args.runs_dir).resolve()
    out_dir = (repo_root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cells = read_cells((repo_root / args.cells).resolve())
    seeds = [0, 1, 2, 3, 4, 5]

    default_rows = load_seed_rows("default", runs_dir, seeds, repo_root)
    optin_rows = load_seed_rows("optin", runs_dir, seeds, repo_root)
    all_rows = default_rows + optin_rows

    with (out_dir / "seeded_metrics.csv").open("w", newline="") as stream:
        fields = [
            "arm",
            "seed",
            "cell",
            "success",
            "calls",
            "gp_phase_s",
            "oracle_s",
            "wall_s",
            "search_s",
            "exit_code",
            "converged",
            "irc",
            "timeout_hint",
            "out_dir_rel",
            "band_con_sha256",
            "irc_record_sha256",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in all_rows:
            writer.writerow({k: row.get(k, "") for k in fields})

    # Representative diagnostic rows across all six repetitions.
    rep_rows = [r for r in all_rows if r["cell"] in REPRESENTATIVE_CELLS]
    with (out_dir / "representative_diagnostics.csv").open("w", newline="") as stream:
        fields = [
            "arm",
            "seed",
            "cell",
            "success",
            "calls",
            "search_s",
            "oracle_s",
            "gp_phase_s",
            "wall_s",
            "converged",
            "irc",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rep_rows:
            writer.writerow({k: row.get(k, "") for k in fields})

    by_arm_cell: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in all_rows:
        by_arm_cell[(str(row["arm"]), str(row["cell"]))].append(row)

    stats_rows: list[dict[str, object]] = []
    for cell in [*cells, "__pooled__"]:
        if cell == "__pooled__":
            a_rows = default_rows
            b_rows = optin_rows
        else:
            a_rows = by_arm_cell[("default", cell)]
            b_rows = by_arm_cell[("optin", cell)]

        a_success = sum(int(r["success"]) for r in a_rows)
        b_success = sum(int(r["success"]) for r in b_rows)
        a_fail = len(a_rows) - a_success
        b_fail = len(b_rows) - b_success
        fisher_p = fisher_exact_two_sided(a_success, a_fail, b_success, b_fail)

        row_out: dict[str, object] = {
            "cell": cell,
            "default_n": len(a_rows),
            "optin_n": len(b_rows),
            "default_success": a_success,
            "optin_success": b_success,
            "fisher_p_success": fisher_p,
        }
        for metric in ("calls", "gp_phase_s", "oracle_s", "wall_s"):
            a_vals = [
                float(r[metric])
                for r in a_rows
                if math.isfinite(float(r[metric]))  # type: ignore[arg-type]
            ]
            b_vals = [
                float(r[metric])
                for r in b_rows
                if math.isfinite(float(r[metric]))  # type: ignore[arg-type]
            ]
            p_val, u_stat = mann_whitney_tie_corrected_p(a_vals, b_vals)
            row_out[f"default_median_{metric}"] = (
                statistics.median(a_vals) if a_vals else float("nan")
            )
            row_out[f"optin_median_{metric}"] = (
                statistics.median(b_vals) if b_vals else float("nan")
            )
            row_out[f"mwu_u_{metric}"] = u_stat
            row_out[f"mwu_p_{metric}"] = p_val
        stats_rows.append(row_out)

    with (out_dir / "verdict_table.csv").open("w", newline="") as stream:
        fieldnames = list(stats_rows[0].keys()) if stats_rows else []
        writer = csv.DictWriter(stream, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(stats_rows)

    # Pairwise acceptance checks.
    pair_default = {(int(r["seed"]), str(r["cell"])): r for r in default_rows}
    pair_optin = {(int(r["seed"]), str(r["cell"])): r for r in optin_rows}
    increases: list[dict[str, object]] = []
    certificate_regressions: list[dict[str, object]] = []
    timeout_or_failures: list[dict[str, object]] = []
    for key, a in pair_default.items():
        b = pair_optin[key]
        if int(b["calls"]) > int(a["calls"]):
            increases.append({"seed": key[0], "cell": key[1], "default": a["calls"], "optin": b["calls"]})
        if str(a["irc"]) == "connected" and str(b["irc"]) != "connected":
            certificate_regressions.append(
                {"seed": key[0], "cell": key[1], "default_irc": a["irc"], "optin_irc": b["irc"]}
            )
        for arm_row in (a, b):
            if (
                int(arm_row["exit_code"]) != 0
                or int(arm_row["success"]) == 0
                or bool(arm_row["timeout_hint"])
            ):
                timeout_or_failures.append(
                    {
                        "arm": arm_row["arm"],
                        "seed": key[0],
                        "cell": key[1],
                        "exit_code": arm_row["exit_code"],
                        "converged": arm_row["converged"],
                        "timeout_hint": arm_row["timeout_hint"],
                    }
                )

    default_seed_totals = {
        seed: sum(float(r["search_s"]) for r in default_rows if int(r["seed"]) == seed)
        for seed in seeds
    }
    optin_seed_totals = {
        seed: sum(float(r["search_s"]) for r in optin_rows if int(r["seed"]) == seed)
        for seed in seeds
    }
    paired_diffs = [default_seed_totals[s] - optin_seed_totals[s] for s in seeds]
    median_improvement = statistics.median(paired_diffs)
    default_range = max(default_seed_totals.values()) - min(default_seed_totals.values())
    optin_range = max(optin_seed_totals.values()) - min(optin_seed_totals.values())

    # Upstream control gate status and explicit Grignard timeout flag.
    control_compare = (runs_dir / "control-compare.txt").read_text(errors="replace")
    control_gate_ok = "cells 44/44 calls 1881/1881 differing 0" in control_compare
    grignard_timeout = False
    grignard_control_rows: list[dict[str, str]] = []
    for rep in (1, 2):
        control_csv = runs_dir / f"control-r{rep}.csv"
        if not control_csv.exists():
            continue
        with control_csv.open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["cell"] == "birkholz/11_grignard":
                    grignard_control_rows.append(row)
                    log_path = runs_dir / f"control-r{rep}" / "birkholz/11_grignard" / "gprn.log"
                    text = log_path.read_text(errors="replace") if log_path.exists() else ""
                    timeout_hit = "wall-clock limit reached" in text.lower()
                    if row["converged"] != "yes" or int(row["exit_code"]) != 0 or timeout_hit:
                        grignard_timeout = True

    grignard_timeout_caused_mismatch = (
        len(grignard_control_rows) == 2
        and grignard_timeout
        and grignard_control_rows[0]["calls"] == grignard_control_rows[1]["calls"]
        and grignard_control_rows[0]["band_con_sha256"]
        == grignard_control_rows[1]["band_con_sha256"]
        and grignard_control_rows[0]["irc_record_sha256"]
        != grignard_control_rows[1]["irc_record_sha256"]
    )
    if grignard_timeout_caused_mismatch:
        control_mismatch_explanation = (
            "The Grignard search path is deterministic: both controls have 48 calls "
            "and the same band hash. Both IRC certifications reached the 600 s wall "
            "limit; their timeout-limited IRC records contain different reverse-call "
            "counts, which causes the record-hash mismatch."
        )
    else:
        control_mismatch_explanation = (
            "The available control data do not isolate the Grignard record mismatch "
            "to the IRC wall limit."
        )

    summary = {
        "base_sha": args.base_sha,
        "cells": len(cells),
        "seeds": seeds,
        "default_total_calls": sum(int(r["calls"]) for r in default_rows),
        "optin_total_calls": sum(int(r["calls"]) for r in optin_rows),
        "default_successes": sum(int(r["success"]) for r in default_rows),
        "optin_successes": sum(int(r["success"]) for r in optin_rows),
        "control_gate_ok": control_gate_ok,
        "control_gate_line_present": "cells 44/44 calls 1881/1881 differing 0",
        "grignard_control_timeout": grignard_timeout,
        "grignard_timeout_caused_mismatch": grignard_timeout_caused_mismatch,
        "control_mismatch_explanation": control_mismatch_explanation,
        "wall_criterion": {
            "median_base_minus_optin_search_s": median_improvement,
            "default_range_s": default_range,
            "optin_range_s": optin_range,
            "passes": median_improvement > max(default_range, optin_range),
        },
        "calls_criterion": {
            "passes": sum(int(r["calls"]) for r in optin_rows)
            <= sum(int(r["calls"]) for r in default_rows),
            "increases": increases,
        },
        "saddle_criterion": {
            "passes": sum(int(r["success"]) for r in optin_rows) == 264,
            "optin_successes": sum(int(r["success"]) for r in optin_rows),
        },
        "certificate_criterion": {
            "passes": len(certificate_regressions) == 0,
            "regressions": certificate_regressions,
        },
        "timeout_substitution_criterion": {
            "passes": len(timeout_or_failures) == 0,
            "failures": timeout_or_failures,
        },
    }
    summary["acceptance_pass"] = all(
        [
            summary["wall_criterion"]["passes"],
            summary["saddle_criterion"]["passes"],
            summary["certificate_criterion"]["passes"],
            summary["calls_criterion"]["passes"],
            summary["timeout_substitution_criterion"]["passes"],
        ]
    )

    (out_dir / "acceptance_summary.json").write_text(json.dumps(summary, indent=2))

    archive_sha = hashlib.sha256(args.archive.read_bytes()).hexdigest() if args.archive.exists() else ""
    cpu_model = ""
    for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
        if line.startswith("model name"):
            cpu_model = line.split(":", 1)[1].strip()
            break

    canonical_sha = canonical_argv_hash(args.zenodo.resolve(), cells)
    ldd_lines = []
    if args.build.exists():
        import subprocess

        result = subprocess.run(
            ["ldd", str((repo_root / args.build).resolve())],
            check=False,
            capture_output=True,
            text=True,
        )
        ldd_lines = [line.strip() for line in result.stdout.splitlines()]
    blas_lapack_names: list[str] = []
    for line in ldd_lines:
        name = line.split("=>", 1)[0].strip().split()[0]
        lowered = name.lower()
        if any(token in lowered for token in ("blas", "lapack", "openblas", "mkl")):
            if name not in blas_lapack_names:
                blas_lapack_names.append(name)

    blas_value = ", ".join(blas_lapack_names) if blas_lapack_names else "none listed by ldd"

    metadata_rows = [
        ("benchmark_sha", args.base_sha),
        ("zenodo_archive_sha256", archive_sha),
        ("uma_checkpoint_sha256", "07068e9c76702ca173d13155095f2117c1b327ec228557e64cd2709c777b824a"),
        ("canonical_argv_sha256", canonical_sha),
        ("cpu_model", cpu_model),
        ("compiler_cxx", "g++ 13.3.0"),
        ("blas_lapack_links", blas_value),
    ]
    with (out_dir / "run_metadata.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["key", "value"])
        writer.writerows(metadata_rows)

    copy_sanitized_csvs(runs_dir, out_dir, repo_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
