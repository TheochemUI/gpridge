#!/usr/bin/env python3
"""Compare two run_uma_cells.py CSVs cell by cell.

usage: compare.py A.csv B.csv
Exit 0 when every cell in both has the same calls, IRC label, exit code
and band and certificate bytes.
"""

from __future__ import annotations

import csv
import sys

KEYS = ("calls", "irc", "exit_code", "band_con_sha256", "irc_record_sha256")


def main() -> int:
    a, b = ({r["cell"]: r for r in csv.DictReader(open(p))} for p in sys.argv[1:3])
    differ = 0
    for cell in a.keys() | b.keys():
        if cell not in a or cell not in b:
            print(f"{cell}: only in {'A' if cell in a else 'B'}")
            differ += 1
            continue
        changed = [k for k in KEYS if a[cell][k] != b[cell][k]]
        if changed:
            differ += 1
            print(cell, " ".join(f"{k}={a[cell][k][:16]}/{b[cell][k][:16]}" for k in changed))
    total = lambda rows: sum(int(r["calls"] or 0) for r in rows.values())
    print(f"cells {len(a)}/{len(b)} calls {total(a)}/{total(b)} differing {differ}")
    return 0 if differ == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
