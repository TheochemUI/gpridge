#!/usr/bin/env python3
"""Pair a fleet result file against the published ChemPhysChem OTGP baseline.

Reads lines of the form ``<spin>/<mol_id> rc=<int> evals=<int> conv=<0|1>``
and joins them to ``bench/elja/baselines/otgp_cpc.csv`` on (spin, mol_id).
Reports both arms restricted to the systems where both converged, which is
the only comparison that carries meaning: an unconverged search has no
call count to compare.

    python pair_vs_cpc.py results.txt [baseline.csv]
"""

import csv
import re
import statistics
import sys
from pathlib import Path

# A timed-out cell reports its evals field as empty or NA; either way it is
# a failure, not a missing row, so the pattern accepts both and the conv
# flag rejects them. Dropping such rows would silently shrink the fleet.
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
        spin = m["spin"].rstrip("s") + "s"  # singlet -> singlets
        out[(spin, m["mol"])] = {
            "evals": int(m["evals"]) if m["evals"].isdigit() else None,
            "conv": m["conv"] == "1" and int(m["rc"]) == 0 and m["evals"].isdigit(),
        }
    return out


def read_baseline(path):
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            # Unconverged reference searches carry blank measurement columns.
            calls = row["pes_calls"].strip()
            out[(row["spin"], row["mol_id"])] = {
                "evals": int(calls) if calls else None,
                "conv": row["success"].lower() == "true" and bool(calls),
            }
    return out


def summarize(name, values):
    return (
        f"{name:10s} n={len(values):3d}  total={sum(values):6d}  "
        f"mean={statistics.mean(values):6.2f}  "
        f"median={statistics.median(values):6.1f}"
    )


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    here = Path(__file__).resolve().parent
    results = read_results(sys.argv[1])
    baseline_path = (
        sys.argv[2] if len(sys.argv) > 2
        else here.parent / "baselines" / "otgp_cpc.csv"
    )
    baseline = read_baseline(baseline_path)

    shared = sorted(set(results) & set(baseline))
    ours_conv = [k for k in shared if results[k]["conv"]]
    ref_conv = [k for k in shared if baseline[k]["conv"]]
    both = [k for k in shared if results[k]["conv"] and baseline[k]["conv"]]

    print(f"systems attempted     {len(results)}")
    print(f"systems in baseline   {len(baseline)}")
    print(f"overlap               {len(shared)}")
    print(f"converged, this work  {len(ours_conv)}/{len(shared)}")
    print(f"converged, reference  {len(ref_conv)}/{len(shared)}")
    print(f"converged, both       {len(both)}")
    print()
    print(summarize("this work", [results[k]["evals"] for k in both]))
    print(summarize("reference", [baseline[k]["evals"] for k in both]))
    print()

    deltas = [results[k]["evals"] - baseline[k]["evals"] for k in both]
    wins = sum(d < 0 for d in deltas)
    ties = sum(d == 0 for d in deltas)
    print(f"per-system: {wins} fewer, {ties} equal, {len(deltas) - wins - ties} more")
    if deltas:
        print(f"mean delta  {statistics.mean(deltas):+.2f} calls/system")

    only_ours = [k for k in shared if results[k]["conv"] and not baseline[k]["conv"]]
    only_ref = [k for k in shared if baseline[k]["conv"] and not results[k]["conv"]]
    if only_ours:
        print(f"converged here, not in reference: {len(only_ours)} {only_ours[:8]}")
    if only_ref:
        print(f"converged in reference, not here: {len(only_ref)} {only_ref[:8]}")


if __name__ == "__main__":
    main()
