#!/usr/bin/env python3
"""Reprint type-7 operation medians from a scale log."""

import sys
from collections import defaultdict


def median6(vals):
    ordered = sorted(vals)
    return (ordered[2] + ordered[3]) / 2.0


def prediction(line):
    toks = line.split()
    if "pred_e" not in toks or "g" not in toks:
        return None
    energy = float(toks[toks.index("pred_e") + 1])
    start = toks.index("g") + 1
    stop = toks.index("q") if "q" in toks else start + 6
    gradient = [float(x) for x in toks[start:stop]]
    return energy, gradient


def main(path):
    trains = defaultdict(list)
    preds = []
    with open(path) as handle:
        for line in handle:
            if not line.startswith("rep "):
                continue
            toks = line.split()
            kind = toks[toks.index("kind") + 1]
            if "ladder" in toks and toks[toks.index("ladder") + 1] != "strong":
                continue
            if kind not in ("panel", "library", "base"):
                continue
            n = int(toks[toks.index("n") + 1])
            threads = int(toks[toks.index("threads") + 1])
            clock = float(toks[toks.index("operation") + 1])
            trains[(kind, n, threads)].append(clock)
            parsed = prediction(line)
            if parsed is not None:
                preds.append((kind, n, parsed))
    base = {}
    for kind, n, parsed in preds:
        if kind == "base" and n not in base:
            base[n] = parsed
    mismatches = 0
    for kind, n, parsed in preds:
        if kind == "base" or n not in base:
            continue
        energy, gradient = parsed
        ref_e, ref_g = base[n]
        gap = abs(energy - ref_e)
        for left, right in zip(gradient, ref_g):
            gap = max(gap, abs(left - right))
        if gap > 5e-9:
            mismatches += 1
    print("clock operation")
    print(f"pred_mismatches {mismatches}")
    sizes = sorted({n for (_, n, _) in trains})
    for n in sizes:
        panel1 = median6(trains[("panel", n, 1)])
        library = median6(trains[("library", n, 1)])
        base = median6(trains[("base", n, 1)])
        best = min(panel1, library, base)
        print(
            "N=%d panel1 %.6f library %.6f base %.6f best %.6f"
            % (n, panel1, library, base, best)
        )
        for threads in (1, 2, 4, 8):
            panel = median6(trains[("panel", n, threads)])
            print(
                "N=%d T=%d panel %.6f ratio_vs_best %.4f"
                % (n, threads, panel, best / panel)
            )


if __name__ == "__main__":
    main(sys.argv[1])
