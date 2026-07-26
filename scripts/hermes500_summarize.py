#!/usr/bin/env python3
"""Summarize a 500-system Hermes NWChem campaign against the published baselines.

The campaign writes one ``status.json`` per cell under ``<out>/<spin>_<idx>/``.
Both baseline CSVs under ``bench/elja/baselines/`` are keyed by ``(mol_id,
spin)`` with a pluralised spin, and were measured on the same geometries at
HF/3-21G, so ``pes_calls`` is directly comparable to this campaign's oracle
count.

    python3 scripts/hermes500_summarize.py <campaign_dir> [-o report.md]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BASELINES = REPO / "bench" / "elja" / "baselines"


def read_baseline(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with path.open() as fh:
        return {(r["mol_id"], r["spin"]): r for r in csv.DictReader(fh)}


def load_cells(root: Path) -> list[dict]:
    """Accept either the Snakemake layout (``<system>/<cfg>/np*/trial*/run.json``)
    or a flat ``<system>/status.json`` tree."""
    cells = []
    for pattern in ("*/*/np*/trial*/run.json", "*/status.json"):
        for path in sorted(root.glob(pattern)):
            try:
                cells.append(json.loads(path.read_text()))
            except json.JSONDecodeError:
                continue
        if cells:
            break
    return cells


def split_system(name: str) -> tuple[str, str]:
    """``hermes_singlet_003`` -> ``('003', 'singlets')``."""
    _, spin, idx = name.split("_", 2)
    return idx, f"{spin}s"


def as_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def summarize(values: list[int]) -> str:
    if not values:
        return "n/a"
    return (
        f"n={len(values)} mean={statistics.mean(values):.1f} "
        f"median={statistics.median(values):.0f}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("campaign_dir", type=Path)
    ap.add_argument("-o", "--output", type=Path)
    args = ap.parse_args()

    gprd = read_baseline(BASELINES / "sella_gprd_jctc.csv")
    idimer = read_baseline(BASELINES / "sella_idimer_cgrot_lbfgs.csv")
    cells = load_cells(args.campaign_dir)

    ours: list[int] = []
    paired_gprd: list[tuple[int, int]] = []
    paired_idimer: list[tuple[int, int]] = []
    converged = 0
    by_outcome: dict[str, int] = {}

    for c in cells:
        outcome = c.get("converged", "none")
        by_outcome[outcome] = by_outcome.get(outcome, 0) + 1
        if outcome != "yes":
            continue
        converged += 1
        n = as_int(c.get("evals"))
        if n is None:
            continue
        ours.append(n)
        key = split_system(c["system"])
        ref_g = as_int(gprd.get(key, {}).get("pes_calls"))
        ref_s = as_int(idimer.get(key, {}).get("pes_calls"))
        if ref_g is not None:
            paired_gprd.append((n, ref_g))
        if ref_s is not None:
            paired_idimer.append((n, ref_s))

    lines = [
        "# Hermes 500 under NWChem HF/3-21G",
        "",
        f"Cells with a result: {len(cells)} / 500",
        f"Converged: {converged}",
        "",
        "| Outcome | Cells |",
        "|---|---:|",
    ]
    for k in sorted(by_outcome):
        lines.append(f"| {k} | {by_outcome[k]} |")

    lines += ["", "## Oracle calls, converged cells", "", f"- this work: {summarize(ours)}"]
    if paired_gprd:
        wins = sum(1 for a, b in paired_gprd if a < b)
        lines.append(
            f"- vs published GPRD (paired, n={len(paired_gprd)}): "
            f"this {statistics.mean(a for a, _ in paired_gprd):.1f} vs "
            f"{statistics.mean(b for _, b in paired_gprd):.1f}; "
            f"fewer calls on {wins}/{len(paired_gprd)}"
        )
    if paired_idimer:
        wins = sum(1 for a, b in paired_idimer if a < b)
        lines.append(
            f"- vs iDimer, CG rotation + L-BFGS translation "
            f"(paired, n={len(paired_idimer)}): "
            f"this {statistics.mean(a for a, _ in paired_idimer):.1f} vs "
            f"{statistics.mean(b for _, b in paired_idimer):.1f}; "
            f"fewer calls on {wins}/{len(paired_idimer)}"
        )

    text = "\n".join(lines) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
