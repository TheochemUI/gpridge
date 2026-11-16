#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare two label trees of run_cell.py outputs cell by cell.

Reads runs.csv written by logs_to_csv.py and checks calls, convergence,
certification, true force, barrier, refits and band.con bytes.
"""

import argparse
import csv
import filecmp
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("runs_csv")
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
args = ap.parse_args()

rows = {}
with open(args.runs_csv) as handle:
    runs = list(csv.DictReader(handle))
for r in runs:
    label = os.path.basename(os.path.dirname(os.path.dirname(r["run_dir"])))
    rows[(label, r["cell_set"], r["cell"])] = r

fields = [
    "calls_to_convergence",
    "converged",
    "certified",
    "true_force_eV_A",
    "barrier_eV",
    "refits",
]
cells = sorted({(s, c) for (l, s, c) in rows if l == args.a})
tot = {args.a: 0, args.b: 0}
wall = {args.a: 0.0, args.b: 0.0}
diffs = 0
for s, c in cells:
    a, b = rows.get((args.a, s, c)), rows.get((args.b, s, c))
    if b is None:
        print(f"{s}/{c}: missing in {args.b}")
        diffs += 1
        continue
    for lab, r in ((args.a, a), (args.b, b)):
        tot[lab] += int(r["calls_to_convergence"])
        wall[lab] += float(r["search_s"] or 0)
    bad = [f for f in fields if a[f] != b[f]]
    same_con = filecmp.cmp(
        os.path.join(a["run_dir"], "band.con"),
        os.path.join(b["run_dir"], "band.con"),
        shallow=False,
    )
    if bad or not same_con:
        diffs += 1
        print(
            f"{s}/{c}: "
            + ", ".join(f"{f} {a[f]} vs {b[f]}" for f in bad)
            + ("" if same_con else " band.con differs")
        )
print(
    f"cells {len(cells)}  total calls {args.a}={tot[args.a]} "
    f"{args.b}={tot[args.b]}  search seconds {args.a}={wall[args.a]:.1f} "
    f"{args.b}={wall[args.b]:.1f}  differing cells {diffs}"
)
sys.exit(1 if diffs else 0)
