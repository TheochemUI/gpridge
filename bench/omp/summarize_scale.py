#!/usr/bin/env python3
"""Reprint type-7 train medians from a scale log."""

import sys
from collections import defaultdict


def median6(vals):
    ordered = sorted(vals)
    return (ordered[2] + ordered[3]) / 2.0


def main(path):
    trains = defaultdict(list)
    with open(path) as handle:
        for line in handle:
            if not line.startswith("rep "):
                continue
            toks = line.split()
            kind = toks[3]
            if kind not in ("panel", "library", "base"):
                continue
            n = int(toks[toks.index("n") + 1])
            threads = int(toks[toks.index("threads") + 1])
            train = float(toks[toks.index("train") + 1])
            trains[(kind, n, threads)].append(train)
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
