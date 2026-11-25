#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.
"""Summaries, ratios and slopes for the radial mean derivative timings.

Reads raw/radial-seed{1..6}.json.gz (main grid), raw/radial-seed1-aa.json.gz
(A/A rerun of seed 1), counts.tsv and instructions.tsv from this directory and
writes summary.csv, ratios.csv, slopes.csv, aa.csv, contradictions.csv and
failures.csv next to them. Everything is recomputed from the raw JSON.

Statistics:
- summary: median and IQR of real time per evaluation over all seeds and
  repetitions of a benchmark.
- ratios: per seed, the median over repetitions of method / analytic; the
  point estimate is the median over seeds and the 95% CI is the percentile
  bootstrap over seeds (seeds resampled with replacement, the same draws for
  every cell, NDRAWS draws, rng seed RNG_SEED).
- A/A band: per benchmark, median(seed 1 rerun) / median(seed 1); the band is
  the 5th to 95th percentile over benchmarks. A ratio is "different" only if
  its whole CI lies outside the band. A second verdict uses the band widened
  to be closed under inversion, [min(p5, 1/p95), max(p95, 1/p5)].
- slopes: least squares of log(median time) against log n at fixed m and
  against log m at fixed n, with a bootstrap CI from the same seed draws.
- contradictions: in every cell with instruction counts, each method pair
  ordered by instructions; flagged when the timing CI of the cheaper/dearer
  ratio lies wholly above 1 (and, separately, wholly above the symmetric
  A/A band).

Usage: python3 analyze.py
"""

import csv
import gzip
import json
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
SEEDS = (1, 2, 3, 4, 5, 6)
PROFILES = ("se", "m32", "m52")
METHODS = ("analytic", "generated", "hyperdual", "jet")
KINDS = ("hvp", "hessian")
NS = (8, 32, 128, 512)
MS = (3, 9, 27, 81)
REPS = 10
NDRAWS = 10000
RNG_SEED = 20261120
TO_NS = {"ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}


def load_runs(path, failures, tag):
    """Map benchmark name -> list of per-repetition real times in ns."""
    with gzip.open(path, "rt") as f:
        doc = json.load(f)
    runs = {}
    for b in doc["benchmarks"]:
        if b.get("run_type") != "iteration":
            continue
        name = b["run_name"]
        if b.get("error_occurred"):
            failures.append((tag, name, b.get("error_message", "")))
            continue
        runs.setdefault(name, []).append(b["real_time"] * TO_NS[b["time_unit"]])
    return runs


def bench_name(profile, method, kind, n, m):
    return f"{profile}/{method}/{kind}/{n}/{m}"


def read_tsv(path, key_cols, value_col):
    out = {}
    if not path.exists():
        return out
    with open(path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            key = tuple(row[c] for c in key_cols)
            out[key] = int(row[value_col])
    return out


def ci(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def verdict(lo, hi, band_lo, band_hi):
    if lo > band_hi:
        return "slower"
    if hi < band_lo:
        return "faster"
    return "not different"


def fit_slope(x, y):
    """Least-squares slope of y on x along the last axis."""
    x = np.asarray(x, dtype=float)
    xc = x - x.mean()
    yc = y - y.mean(axis=-1, keepdims=True)
    return (yc * xc).sum(axis=-1) / (xc * xc).sum()


def fmt(v):
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.6g}"
    return v


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([fmt(v) for v in r])


def main():
    failures = []
    seed_runs = {
        s: load_runs(HERE / "raw" / f"radial-seed{s}.json.gz", failures, f"seed{s}")
        for s in SEEDS
    }
    aa_runs = load_runs(HERE / "raw" / "radial-seed1-aa.json.gz", failures, "seed1-aa")

    names = [
        bench_name(p, me, k, n, m)
        for p in PROFILES
        for me in METHODS
        for k in KINDS
        for n in NS
        for m in MS
    ]
    for tag, runs in [
        *((f"seed{s}", seed_runs[s]) for s in SEEDS),
        ("seed1-aa", aa_runs),
    ]:
        for name in names:
            got = len(runs.get(name, []))
            if got != REPS and not any(f[0] == tag and f[1] == name for f in failures):
                failures.append((tag, name, f"{got} of {REPS} repetitions"))
    failed = {f[1] for f in failures}

    counts = read_tsv(
        HERE / "counts.tsv", ("profile", "method", "kind", "n", "m"), "total"
    )
    instr = read_tsv(
        HERE / "instructions.tsv",
        ("profile", "method", "kind", "n", "m"),
        "instructions",
    )

    # Per-seed medians over repetitions: med[name] -> array over SEEDS.
    med = {}
    pooled = {}
    for name in names:
        if name in failed:
            continue
        med[name] = np.array([np.median(seed_runs[s][name]) for s in SEEDS])
        pooled[name] = np.concatenate([seed_runs[s][name] for s in SEEDS])

    rng = np.random.default_rng(RNG_SEED)
    draws = rng.integers(0, len(SEEDS), size=(NDRAWS, len(SEEDS)))

    # A/A band.
    aa_rows = []
    aa_ratios = []
    for name in names:
        if name in failed:
            continue
        r = float(np.median(aa_runs[name]) / np.median(seed_runs[1][name]))
        aa_ratios.append(r)
        aa_rows.append(
            (
                name,
                float(np.median(seed_runs[1][name])),
                float(np.median(aa_runs[name])),
                r,
            )
        )
    aa_ratios = np.array(aa_ratios)
    aa_p5, aa_med, aa_p95 = (float(v) for v in np.percentile(aa_ratios, [5, 50, 95]))
    # The orientation of an A/A ratio (rerun/first or first/rerun) is
    # arbitrary, so the symmetric band is closed under inversion.
    sym_lo = min(aa_p5, 1.0 / aa_p95)
    sym_hi = max(aa_p95, 1.0 / aa_p5)
    write_csv(
        HERE / "aa.csv",
        ["benchmark", "seed1_median_ns", "seed1_rerun_median_ns", "ratio"],
        aa_rows,
    )

    # Summary.
    rows = []
    for p in PROFILES:
        for k in KINDS:
            for n in NS:
                for m in MS:
                    for me in METHODS:
                        name = bench_name(p, me, k, n, m)
                        key = (p, me, k, str(n), str(m))
                        if name in failed:
                            rows.append(
                                (
                                    p,
                                    k,
                                    n,
                                    m,
                                    me,
                                    "failed",
                                    0,
                                    math.nan,
                                    math.nan,
                                    math.nan,
                                    math.nan,
                                    instr.get(key, ""),
                                    counts.get(key, ""),
                                )
                            )
                            continue
                        x = pooled[name]
                        q1, q2, q3 = np.percentile(x, [25, 50, 75])
                        rows.append(
                            (
                                p,
                                k,
                                n,
                                m,
                                me,
                                "ok",
                                len(x),
                                float(q2),
                                float(q1),
                                float(q3),
                                float(q3 - q1),
                                instr.get(key, ""),
                                counts.get(key, ""),
                            )
                        )
    write_csv(
        HERE / "summary.csv",
        [
            "profile",
            "kind",
            "n",
            "m",
            "method",
            "status",
            "samples",
            "median_ns",
            "q1_ns",
            "q3_ns",
            "iqr_ns",
            "instructions",
            "ops_total",
        ],
        rows,
    )

    # Ratios against analytic.
    rows = []
    for p in PROFILES:
        for k in KINDS:
            for n in NS:
                for m in MS:
                    base = bench_name(p, "analytic", k, n, m)
                    for me in METHODS[1:]:
                        name = bench_name(p, me, k, n, m)
                        ia = instr.get((p, "analytic", k, str(n), str(m)))
                        im = instr.get((p, me, k, str(n), str(m)))
                        iratio = im / ia if ia and im else math.nan
                        if base in failed or name in failed:
                            rows.append(
                                (
                                    p,
                                    k,
                                    n,
                                    m,
                                    f"{me}/analytic",
                                    math.nan,
                                    math.nan,
                                    math.nan,
                                    "failed",
                                    "failed",
                                    iratio,
                                )
                            )
                            continue
                        r = med[name] / med[base]
                        boot = np.median(r[draws], axis=1)
                        lo, hi = ci(boot)
                        rows.append(
                            (
                                p,
                                k,
                                n,
                                m,
                                f"{me}/analytic",
                                float(np.median(r)),
                                lo,
                                hi,
                                verdict(lo, hi, aa_p5, aa_p95),
                                verdict(lo, hi, sym_lo, sym_hi),
                                iratio,
                            )
                        )
    write_csv(
        HERE / "ratios.csv",
        [
            "profile",
            "kind",
            "n",
            "m",
            "ratio",
            "estimate",
            "ci95_lo",
            "ci95_hi",
            "verdict_vs_aa_band",
            "verdict_vs_symmetric_aa_band",
            "instruction_ratio",
        ],
        rows,
    )

    # Slopes.
    rows = []
    for p in PROFILES:
        for me in METHODS:
            for k in KINDS:
                for axis, fixed_vals, var_vals in (("n", MS, NS), ("m", NS, MS)):
                    for fixed in fixed_vals:
                        cells = [
                            bench_name(p, me, k, v, fixed)
                            if axis == "n"
                            else bench_name(p, me, k, fixed, v)
                            for v in var_vals
                        ]
                        fixed_name = "m" if axis == "n" else "n"
                        if any(c in failed for c in cells):
                            rows.append(
                                (
                                    p,
                                    me,
                                    k,
                                    axis,
                                    fixed_name,
                                    fixed,
                                    math.nan,
                                    math.nan,
                                    math.nan,
                                    "failed",
                                )
                            )
                            continue
                        lx = np.log(var_vals)
                        ly = np.log([np.median(pooled[c]) for c in cells])
                        slope = float(fit_slope(lx, ly[None, :])[0])
                        per_seed = np.stack([med[c] for c in cells])
                        boot_y = np.log(np.median(per_seed[:, draws], axis=2))
                        boot = fit_slope(lx, boot_y.T)
                        lo, hi = ci(boot)
                        rows.append(
                            (p, me, k, axis, fixed_name, fixed, slope, lo, hi, "ok")
                        )
    write_csv(
        HERE / "slopes.csv",
        [
            "profile",
            "method",
            "kind",
            "against",
            "fixed",
            "fixed_value",
            "slope",
            "ci95_lo",
            "ci95_hi",
            "status",
        ],
        rows,
    )

    # Timing ranking against instruction ranking.
    rows = []
    for p in PROFILES:
        for k in KINDS:
            for n in NS:
                for m in MS:
                    for i, a in enumerate(METHODS):
                        for b in METHODS[i + 1 :]:
                            ia = instr.get((p, a, k, str(n), str(m)))
                            ib = instr.get((p, b, k, str(n), str(m)))
                            if ia is None or ib is None or ia == ib:
                                continue
                            cheap, dear = (a, b) if ia < ib else (b, a)
                            ic = min(ia, ib)
                            idr = max(ia, ib)
                            nc = bench_name(p, cheap, k, n, m)
                            nd = bench_name(p, dear, k, n, m)
                            if nc in failed or nd in failed:
                                continue
                            r = med[nc] / med[nd]
                            boot = np.median(r[draws], axis=1)
                            lo, hi = ci(boot)
                            rows.append(
                                (
                                    p,
                                    k,
                                    n,
                                    m,
                                    cheap,
                                    dear,
                                    ic,
                                    idr,
                                    ic / idr,
                                    float(np.median(r)),
                                    lo,
                                    hi,
                                    "yes" if lo > 1.0 else "no",
                                    "yes" if lo > sym_hi else "no",
                                )
                            )
    write_csv(
        HERE / "contradictions.csv",
        [
            "profile",
            "kind",
            "n",
            "m",
            "fewer_instr_method",
            "more_instr_method",
            "instr_fewer",
            "instr_more",
            "instr_ratio",
            "time_ratio",
            "time_ci95_lo",
            "time_ci95_hi",
            "contradicts",
            "contradicts_beyond_aa_band",
        ],
        rows,
    )

    write_csv(HERE / "failures.csv", ["run", "benchmark", "error"], failures)

    flagged = [r for r in rows if r[12] == "yes"]
    print(f"benchmarks: {len(names)}, failures: {len(failures)}")
    print(
        f"A/A band over {len(aa_ratios)} benchmarks: median {aa_med:.4f}, "
        f"p5 {aa_p5:.4f}, p95 {aa_p95:.4f}; symmetric band "
        f"[{sym_lo:.4f}, {sym_hi:.4f}]"
    )
    print(
        f"pairs checked against instructions: {len(rows)}, "
        f"contradicting: {len(flagged)}, beyond A/A band: "
        f"{sum(r[13] == 'yes' for r in rows)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
