#!/usr/bin/env python3
"""Compare two run_uma_cells.py CSVs cell by cell.

usage: compare.py A.csv B.csv
Exit 0 when every cell in both has the same calls, IRC label, exit code
and band and certificate bytes.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from run_uma_cells import HERE, read_cells

KEYS = (
    "calls",
    "irc",
    "converged",
    "exit_code",
    "band_con_sha256",
    "irc_record_sha256",
)


def read_results(path: Path, expected: set[str]) -> dict[str, dict[str, str]]:
    rows = {}
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not {"cell", *KEYS}.issubset(reader.fieldnames):
            raise ValueError(f"{path}: missing required CSV columns")
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path}: malformed CSV row")
            cell = row["cell"]
            if cell in rows:
                raise ValueError(f"{path}: duplicate cell {cell}")
            if row["calls"]:
                int(row["calls"])
            int(row["exit_code"])
            rows[cell] = row
    if set(rows) != expected:
        missing = sorted(expected - rows.keys())
        extra = sorted(rows.keys() - expected)
        raise ValueError(f"{path}: missing cells {missing}; unexpected cells {extra}")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--cells", type=Path, default=HERE / "cells.txt")
    args = parser.parse_args(argv)
    try:
        expected = set(read_cells(args.cells))
        a, b = (read_results(path, expected) for path in (args.a, args.b))
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 2
    differ = 0
    for cell in sorted(expected):
        changed = [k for k in KEYS if a[cell][k] != b[cell][k]]
        if changed:
            differ += 1
            print(
                cell,
                " ".join(f"{k}={a[cell][k][:16]}/{b[cell][k][:16]}" for k in changed),
            )
    totals = [sum(int(r["calls"] or 0) for r in rows.values()) for rows in (a, b)]
    print(f"cells {len(a)}/{len(b)} calls {totals[0]}/{totals[1]} differing {differ}")
    return 0 if differ == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
