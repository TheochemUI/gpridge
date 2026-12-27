#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Check every prediction and report medians of strong-scaling runs."""

import math
import sys
from collections import defaultdict
from statistics import median


TOL = 5e-9


def parse_pred(line):
    toks = line.split()
    if "pred_e" not in toks or "g" not in toks:
        return None
    try:
        energy = float(toks[toks.index("pred_e") + 1])
    except (ValueError, IndexError):
        return "nonfinite"
    start = toks.index("g") + 1
    end = toks.index("q") if "q" in toks else len(toks)
    raw = toks[start:end]
    if len(raw) != 6:
        return "dim"
    try:
        gradient = [float(x) for x in raw]
    except ValueError:
        return "nonfinite"
    if not math.isfinite(energy) or any(not math.isfinite(x) for x in gradient):
        return "nonfinite"
    return energy, gradient


def measurement(line):
    """Extract a timed operation. Failed cells cannot supply a speedup."""
    tokens = line.split()
    try:
        clock = float(tokens[tokens.index("operation") + 1])
        status = int(tokens[tokens.index("status") + 1])
        blas = int(tokens[tokens.index("blas") + 1])
    except (IndexError, ValueError):
        return None
    if status or blas != 1 or not math.isfinite(clock) or clock <= 0:
        return None
    return clock


def check_predictions(preds):
    base = {}
    for kind, n, _, pred in preds:
        if kind == "base":
            base.setdefault(n, pred)
    missing = {n for _, n, _, _ in preds if n not in base}
    for n in sorted(missing):
        print(f"missing_base n {n}")
    count = len(missing)
    reference = {}
    for kind, n, threads, (energy, gradient) in preds:
        # A tolerance applies only to the independent baseline. Signed zero
        # and the last mantissa bit matter across worker counts and repeats.
        bits = [v.hex() for v in (energy, *gradient)]
        if bits != reference.setdefault((kind, n), bits):
            count += 1
            print(f"pred_bits kind {kind} n {n} threads {threads}")
        if kind == "base" or n not in base:
            continue
        ref_e, ref_g = base[n]
        gap = max(
            abs(energy - ref_e),
            *(abs(x - y) for x, y in zip(gradient, ref_g, strict=True)),
        )
        if gap > TOL:
            count += 1
            print(f"pred_gap kind {kind} n {n} threads {threads} gap {gap:.3e}")
    return count


def strong_summary(ops):
    clocks = defaultdict(list)
    for kind, n, threads, operation in ops:
        clocks[kind, n, threads].append(operation)
    for n in sorted({n for _, n, _ in clocks}):
        if ("base", n, 1) not in clocks or ("panel", n, 1) not in clocks:
            raise ValueError(f"missing serial reference for N={n}")
        panel1 = median(clocks["panel", n, 1])
        base = median(clocks["base", n, 1])
        best = min(panel1, base)
        yield f"N={n} panel1 {panel1:.6f} base {base:.6f} best {best:.6f}"
        yield f"N={n} panel1_minus_base {panel1 - base:+.6f}"
        for kind, size, threads in sorted(clocks):
            if size == n and kind == "panel":
                samples = clocks[kind, n, threads]
                if len(samples) != len(clocks["base", n, 1]):
                    raise ValueError(f"unpaired samples for N={n} T={threads}")
                panel = median(samples)
                yield f"N={n} T={threads} panel {panel:.6f} ratio_vs_best {best / panel:.4f}"


def main(path):
    ops, preds = [], []
    with open(path) as handle:
        for line in handle:
            if not line.startswith("rep "):
                continue
            tokens = line.split()
            kind = tokens[tokens.index("kind") + 1]
            ladder = tokens[tokens.index("ladder") + 1]
            clock = measurement(line)
            pred = parse_pred(line)
            if (
                kind not in ("panel", "base")
                or ladder not in ("strong", "weak")
                or int(tokens[tokens.index("exit") + 1]) != 0
                or clock is None
                or not isinstance(pred, tuple)
            ):
                raise ValueError(f"invalid measurement {line.rstrip()}")
            n = int(tokens[tokens.index("n") + 1])
            threads = int(tokens[tokens.index("threads") + 1])
            preds.append((kind, n, threads, pred))
            if ladder == "strong":
                ops.append((kind, n, threads, clock))
    if not ops:
        raise ValueError("missing strong-scaling measurements")
    print("clock operation")
    mismatches = check_predictions(preds)
    print(f"pred_mismatches {mismatches}")
    if mismatches:
        return 1
    for line in strong_summary(ops):
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
