#!/usr/bin/env python3
"""Emit the org table and prose figures for the NWChem dimer benchmark.

Reads a fleet result file and the published ChemPhysChem baseline, and
writes the five named systems of tab:nwchem-dimer plus the fleet-level
sentence that follows it. Every number the paper states about this
benchmark comes from here, so the table and the prose cannot drift apart.

    python nwchem_dimer_table.py results.txt [baseline.csv]
"""

import csv
import re
import statistics
import sys
from pathlib import Path

# The five systems named in the table, in the order they appear there.
TABLE_CELLS = [
    ("singlets", "000"),
    ("singlets", "079"),
    ("doublets", "000"),
    ("doublets", "119"),
    ("doublets", "001"),
]

LINE = re.compile(
    r"^(?P<spin>\w+)/(?P<mol>\d+)\s+rc=(?P<rc>-?\d+)\s+"
    r"evals=(?P<evals>\d*|NA)\s+conv=(?P<conv>[01])"
)


def read_results(path):
    out = {}
    for line in Path(path).read_text().splitlines():
        m = LINE.match(line.strip())
        if not m:
            continue
        spin = m["spin"].rstrip("s") + "s"
        out[(spin, m["mol"])] = {
            "evals": int(m["evals"]) if m["evals"].isdigit() else None,
            "conv": m["conv"] == "1" and int(m["rc"]) == 0 and m["evals"].isdigit(),
        }
    return out


def read_baseline(path):
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            calls = row["pes_calls"].strip()
            out[(row["spin"], row["mol_id"])] = {
                "evals": int(calls) if calls else None,
                "conv": row["success"].lower() == "true" and bool(calls),
            }
    return out


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    here = Path(__file__).resolve().parent
    ours = read_results(sys.argv[1])
    baseline = read_baseline(
        sys.argv[2] if len(sys.argv) > 2
        else here.parent / "baselines" / "otgp_cpc.csv"
    )

    print("#+NAME: tab:nwchem-dimer")
    print("| System      | Reference calls | This work | Ratio |")
    print("|-------------+-----------------+-----------+-------|")
    ref_total = ours_total = 0
    for spin, mol in TABLE_CELLS:
        b = baseline.get((spin, mol), {})
        o = ours.get((spin, mol), {})
        if not (b.get("conv") and o.get("conv")):
            print(f"| {spin[:-1]} {mol} | (unconverged in one arm) | | |")
            continue
        ratio = o["evals"] / b["evals"]
        print(
            f"| {spin[:-1]} {mol} | {b['evals']:15d} | {o['evals']:9d} "
            f"| {ratio:5.2f} |"
        )
        ref_total += b["evals"]
        ours_total += o["evals"]
    if ref_total:
        print(
            f"| total       | {ref_total:15d} | {ours_total:9d} "
            f"| {ours_total / ref_total:5.2f} |"
        )

    shared = sorted(set(ours) & set(baseline))
    both = [k for k in shared if ours[k]["conv"] and baseline[k]["conv"]]
    if not both:
        return 0
    o_calls = [ours[k]["evals"] for k in both]
    b_calls = [baseline[k]["evals"] for k in both]
    o_conv = sum(1 for k in shared if ours[k]["conv"])
    b_conv = sum(1 for k in shared if baseline[k]["conv"])
    excess = 100.0 * (sum(o_calls) - sum(b_calls)) / sum(b_calls)
    wins = sum(ours[k]["evals"] < baseline[k]["evals"] for k in both)
    print()
    print("Fleet figures for the prose:")
    print(f"  systems compared      {len(shared)}")
    print(f"  converged, this work  {o_conv}")
    print(f"  converged, reference  {b_conv}")
    print(f"  paired on             {len(both)}")
    print(
        f"  mean calls            {statistics.mean(o_calls):.1f} "
        f"against {statistics.mean(b_calls):.1f}"
    )
    print(
        f"  median calls          {statistics.median(o_calls):.0f} "
        f"against {statistics.median(b_calls):.0f}"
    )
    print(f"  excess                {excess:+.1f}%")
    print(f"  fewer calls on        {wins} of {len(both)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
