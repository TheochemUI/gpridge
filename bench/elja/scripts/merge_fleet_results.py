#!/usr/bin/env python3
"""Merge fleet result files, later files overriding earlier ones per cell.

Usage: merge_fleet_results.py BASE [OVERRIDE ...]

A cell re-run under a longer wall supersedes the capped attempt, so the last
file naming a cell wins. Prints the merged rows and a convergence summary on
stderr so the output can be piped straight into the pairing scripts.
"""
import sys


def load(path):
    out = {}
    for line in open(path):
        f = line.split()
        if not f or "/" not in f[0]:
            continue
        out[f[0]] = line.rstrip("\n")
    return out


def main():
    merged = {}
    for path in sys.argv[1:]:
        merged.update(load(path))

    conv = fail = 0
    reasons = {}
    for line in merged.values():
        d = dict(x.split("=", 1) for x in line.split()[1:] if "=" in x)
        if d.get("conv") == "1":
            conv += 1
        else:
            fail += 1
            reasons[d.get("rc", "?")] = reasons.get(d.get("rc", "?"), 0) + 1
        print(line)

    total = conv + fail
    pct = 100.0 * conv / total if total else 0.0
    print(f"cells {total}  converged {conv} ({pct:.1f}%)  failed {fail}",
          file=sys.stderr)
    for rc, n in sorted(reasons.items()):
        print(f"  rc={rc}: {n}", file=sys.stderr)


if __name__ == "__main__":
    main()
