#!/usr/bin/env python3
"""Run 10 timings. Both searches, repeated in fresh single-thread processes.

Repeat i runs ``run10_case.py search --serial`` for direct and then gp when i
is even, and gp and then direct when i is odd, so a drift of the machine
falls on both methods alike. Each search is a new process with one BLAS and
OpenMP thread and tblite in that process. Repeat i writes its search JSON,
log and orbits under bench/instanton_gp/runs/run10/logs/timing/r<i>/, and this script writes
bench/instanton_gp/runs/run10/logs/timing/summary.json and timing.txt.

Statistics. For n sorted samples s_1 ≤ ... ≤ s_n the median is the middle
sample, or the mean of the middle two, and the interquartile range is the
difference of the hinges, the medians of the lower and upper halves (Tukey,
Exploratory Data Analysis, 1977, ch. 2). For n = 6 these are (s_3 + s_4)/2
and s_5 - s_2. Six repeats is the default, the fewest the review asks for.

Identity. The orbits of every repeat are compared bit for bit with those of
repeat 0 and with the searches of run10/logs (run10_case.py main). The
summary keeps the sha256 of every orbit file, so the repository can hold
the summary without the orbit files of the repeats.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)

import arrays  # noqa: E402
import provenance  # noqa: E402

LOGS = os.path.join(HERE, "runs", "run10", "logs")
OUT = os.path.join(LOGS, "timing")
METHODS = ("direct", "gp")
THREADS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)


def median_iqr(values):
    s = sorted(float(v) for v in values)
    n = len(s)

    def mid(part):
        m = len(part)
        return part[m // 2] if m % 2 else 0.5 * (part[m // 2 - 1] + part[m // 2])

    lower, upper = s[: (n + 1) // 2], s[n // 2 :]
    return {
        "median": mid(s),
        "iqr": mid(upper) - mid(lower),
        "min": s[0],
        "max": s[-1],
        "n": n,
        "sorted": s,
    }


def stages(summary):
    """Seconds by stage of one search, from its JSON."""
    parts = ("tblite", "gp_fit", "gp_hessian", "newton_linear_algebra")
    out = {"search": summary["seconds"], "tblite": summary["calls"]["tblite_seconds"]}
    out.update({name: summary["breakdown"][name] for name in ("seed", *parts[1:])})
    out["other"] = out["search"] - sum(out[name] for name in parts)
    for row in summary["rows"]:
        out[f"K{row['K']}"] = row["seconds"]
        if summary["method"] == "gp":
            out[f"K{row['K']}_fit"] = row["gp_fit_seconds"]
    return out


def run_one(method, out_dir):
    env = dict(os.environ)
    env.update({name: "1" for name in THREADS})
    cmd = [
        sys.executable,
        os.path.join(HERE, "run10_case.py"),
        "search",
        "--method",
        method,
        "--serial",
        "--out",
        os.path.relpath(out_dir, ROOT),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{method} search failed:\n{proc.stderr}")
    with open(os.path.join(out_dir, f"search-{method}.json")) as handle:
        summary = json.load(handle)
    return wall, summary


def same_orbits(a, b):
    za, zb = arrays.load(a), arrays.load(b)
    keys = sorted(k for k in za if not k.startswith("below_eta"))
    return keys == sorted(k for k in zb if not k.startswith("below_eta")) and all(
        np.array_equal(za[k], zb[k]) for k in keys
    )


def sha256(path):
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    os.makedirs(OUT, exist_ok=True)
    record = provenance.record()
    raw = {method: [] for method in METHODS}
    with open(os.path.join(OUT, "timing.txt"), "w") as log:
        for i in range(args.repeats):
            order = METHODS if i % 2 == 0 else METHODS[::-1]
            out_dir = os.path.join(OUT, f"r{i}")
            os.makedirs(out_dir, exist_ok=True)
            for method in order:
                wall, summary = run_one(method, out_dir)
                row = {
                    "repeat": i,
                    "method": method,
                    "process_wall": wall,
                    "gradients": summary["calls"]["misses"],
                    "K_top": summary["K_top"],
                    "stages": stages(summary),
                }
                raw[method].append(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(
                    json.dumps(
                        {
                            k: row[k]
                            for k in ("repeat", "method", "process_wall", "gradients")
                        }
                    ),
                    flush=True,
                )
    stats = {}
    for method, rows in raw.items():
        keys = rows[0]["stages"].keys()
        stats[method] = {
            "process_wall": median_iqr([r["process_wall"] for r in rows]),
            "gradients": sorted({r["gradients"] for r in rows}),
            "stages": {
                key: median_iqr([r["stages"][key] for r in rows]) for key in keys
            },
        }
    identity = {}
    for method in METHODS:
        name = f"search-{method}-orbits.json"
        files = [os.path.join(OUT, f"r{i}", name) for i in range(args.repeats)]
        main_run = os.path.join(LOGS, name)
        has_main = os.path.exists(main_run)
        identity[method] = {
            "repeats_equal_r0": all(same_orbits(files[0], f) for f in files[1:]),
            "r0_equal_main": has_main and same_orbits(files[0], main_run),
            "sha256": {
                **{f"r{i}": sha256(f) for i, f in enumerate(files)},
                "main": sha256(main_run) if has_main else None,
            },
        }
    ratio = (
        stats["gp"]["stages"]["search"]["median"]
        / stats["direct"]["stages"]["search"]["median"]
    )
    record["finished"] = provenance.now()
    with open(os.path.join(OUT, "summary.json"), "w") as handle:
        json.dump(
            {
                "provenance": record,
                "repeats": args.repeats,
                "raw": raw,
                "stats": stats,
                "identity": identity,
                "gp_over_direct_search_median": ratio,
            },
            handle,
            indent=1,
        )
        handle.write("\n")
    print(json.dumps({"identity": identity, "gp_over_direct_search_median": ratio}))


if __name__ == "__main__":
    main()
