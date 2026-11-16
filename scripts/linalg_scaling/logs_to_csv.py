#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Turn gprn scaling logs (run_cell.py output directories) into CSVs.

runs.csv     one row per run: trajectory fields and phase walls.
scaling.csv  per (cell, backend, ranks x threads): median over repeats of
             each phase, speedup and efficiency against the one-core median.

Phase sources in the log:
  factor        "GP kernel times: factor X"  (cumulative team Cholesky wall)
  solve         "GP kernel times: ... solve Y" (cumulative team solve wall)
  variance      sum of pt_var over [gp_oie] lines + the final "variance Z"
  refit         sum of pt_refit over [gp_oie] lines
  cholesky      sum of pt_chol + final "cholesky"
  communication communication_seconds line
  search        "Search time"
The outer loop resets the phase timers after each [gp_oie] line, so the
final "GP phase times" line holds only what ran after the last reset.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

NUM = r"([-+0-9.eE]+|nan|inf)"


def grab(pattern: str, text: str, cast=float, default=None):
    m = re.search(pattern, text, re.MULTILINE)
    return cast(m.group(1)) if m else default


def parse_run(run_dir: Path) -> dict:
    meta = json.loads((run_dir / "run.json").read_text())
    text = (run_dir / "gprn.log").read_text(errors="replace")
    row = {
        "cell_set": meta["cell_set"],
        "cell": meta["cell"],
        "label": meta.get("label", ""),
        "ranks": meta["ranks"],
        "linalg_threads": meta["linalg_threads"],
        "cores": meta["cores"],
        "host": meta["host"],
        "returncode": meta["returncode"],
        "process_wall_s": round(meta["wall_seconds"], 4),
        "run_dir": str(run_dir),
    }
    row["calls_to_convergence"] = grab(
        r"^Oracle calls \(to convergence\): (\d+)", text, int
    )
    row["calls_with_validation"] = grab(
        r"^Oracle calls \(with validation\): (\d+)", text, int
    )
    row["converged"] = grab(r"^Converged: (\w+)", text, str)
    row["certified"] = grab(r"^Certified: (\w+)", text, str)
    row["true_force_eV_A"] = grab(rf"^True force \(eV/A\): {NUM}", text)
    row["barrier_eV"] = grab(rf"^Barrier energy \(eV\): {NUM}", text)
    row["refits"] = grab(r"^GP hyperparameter refits: (\d+)", text, int)
    row["search_s"] = grab(rf"^Search time: {NUM}s", text)
    row["oracle_s"] = grab(rf"^Oracle time: {NUM}s", text)
    row["gp_host_s"] = grab(rf"GP/host time: {NUM}s", text)
    row["factor_s"] = grab(rf"^GP kernel times: factor {NUM}s", text)
    row["solve_s"] = grab(rf"^GP kernel times: factor \S+ solve {NUM}s", text)
    row["communication_s"] = grab(rf"^communication_seconds={NUM}", text)
    final_var = grab(rf"\(variance {NUM}s across", text, default=0.0)
    final_chol = grab(rf"\(cholesky {NUM}s\)", text, default=0.0)
    sums = defaultdict(float)
    outers = 0
    for line in re.findall(r"^\[gp_oie\] .*pt_inner=.*$", text, re.MULTILINE):
        outers += 1
        for key, value in re.findall(r" (pt_\w+)=" + NUM, line):
            sums[key] += float(value)
    row["outer_lines"] = outers
    row["variance_s"] = sums["pt_var"] + final_var
    row["refit_s"] = sums["pt_refit"]
    row["cholesky_phase_s"] = sums["pt_chol"] + final_chol
    row["objective_s"] = sums["pt_obj"]
    row["inner_s"] = sums["pt_inner"]
    row["certificate_s"] = sums["pt_cert"]
    row["predict_s"] = sums["pt_pred"]
    if row["search_s"] is not None and row["factor_s"] is not None:
        row["other_s"] = (
            row["search_s"] - row["oracle_s"] - row["factor_s"] - row["solve_s"]
        )
    return row


PHASES = ["factor_s", "solve_s", "variance_s", "refit_s", "communication_s", "search_s"]


def scaling_rows(runs: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in runs:
        if r["returncode"] != 0 or r["search_s"] is None:
            continue
        groups[
            (r["cell_set"], r["cell"], r["label"], r["ranks"], r["linalg_threads"])
        ].append(r)
    base = {}
    for (cs, cell, label, ranks, threads), rs in groups.items():
        if ranks * threads == 1:
            base[(cs, cell, label)] = {
                p: statistics.median(r[p] for r in rs) for p in PHASES
            }
    out = []
    for (cs, cell, label, ranks, threads), rs in sorted(groups.items()):
        cores = ranks * threads
        row = {
            "cell_set": cs,
            "cell": cell,
            "label": label,
            "ranks": ranks,
            "linalg_threads": threads,
            "cores": cores,
            "repeats": len(rs),
            "calls_to_convergence": ";".join(
                sorted({str(r["calls_to_convergence"]) for r in rs})
            ),
            "true_force_eV_A": ";".join(
                sorted({repr(r["true_force_eV_A"]) for r in rs})
            ),
        }
        ref = base.get((cs, cell, label))
        for p in PHASES:
            values = [r[p] for r in rs]
            med = statistics.median(values)
            row[f"{p}_median"] = med
            row[f"{p}_min"] = min(values)
            row[f"{p}_max"] = max(values)
            if ref and p != "communication_s" and med > 0:
                row[f"{p}_speedup"] = ref[p] / med
                row[f"{p}_efficiency"] = ref[p] / med / cores
        out.append(row)
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prefix", default="")
    args = p.parse_args()
    runs = [
        parse_run(d.parent)
        for root in args.roots
        for d in sorted(root.rglob("run.json"))
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / f"{args.prefix}runs.csv", runs)
    write_csv(args.out / f"{args.prefix}scaling.csv", scaling_rows(runs))
    print(f"{len(runs)} runs -> {args.out}")


if __name__ == "__main__":
    main()
