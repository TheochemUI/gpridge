#!/usr/bin/env python3
"""Join a Hermes NWChem dimer smoke run against the published JCTC baselines.

The smoke run (``scripts/run_hermes_nwchem_smoke.sh``) writes one
``summary.tsv`` whose ``system`` column is ``hermes_<spin>_<id>``.  The two
baseline CSVs under ``bench/elja/baselines/`` are keyed by ``(mol_id, spin)``
with ``spin`` pluralised, and both were measured on the same single-point
geometries at the same level of theory, so ``pes_calls`` is directly
comparable to the smoke run's oracle-call count.

    python3 scripts/hermes_dimer_compare.py <smoke_out_dir> [-o table.md]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
BASELINES = REPO / "bench" / "elja" / "baselines"


def read_baseline(path: Path) -> dict[tuple[str, str], dict[str, str]]:
    with path.open() as fh:
        return {(row["mol_id"], row["spin"]): row for row in csv.DictReader(fh)}


def read_summary(path: Path) -> list[dict[str, str]]:
    with path.open() as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def split_system(name: str) -> tuple[str, str]:
    """``hermes_singlet_003`` -> ``('003', 'singlets')``."""
    _, spin, idx = name.split("_", 2)
    return idx, f"{spin}s"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("smoke_dir", type=Path, help="directory holding summary.tsv")
    ap.add_argument("-o", "--output", type=Path, help="write markdown here")
    args = ap.parse_args()

    gprd_ref = read_baseline(BASELINES / "sella_gprd_jctc.csv")
    sella_ref = read_baseline(BASELINES / "sella_idimer_cgrot_lbfgs.csv")
    rows = read_summary(args.smoke_dir / "summary.tsv")

    lines = [
        "| System | Converged | Calls (this run) | Calls (GPRD, JCTC) "
        "| Calls (Sella iDimer) | Wall (s) | F_last |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    converged = 0
    for row in rows:
        key = split_system(row["system"])
        ours = row["evals"] or "-"
        gprd = gprd_ref.get(key, {}).get("pes_calls", "-")
        sella = sella_ref.get(key, {}).get("pes_calls", "-")
        if row["converged"] == "yes":
            converged += 1
        lines.append(
            f"| {row['system']} | {row['converged']} | {ours} | {gprd} | "
            f"{sella} | {row['wall_s']} | {row['max_force_last']} |"
        )
    lines.append("")
    lines.append(f"Converged {converged} of {len(rows)} cells.")

    text = "\n".join(lines) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
