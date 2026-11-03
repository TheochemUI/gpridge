#!/usr/bin/env python3
"""Time the spectral instanton and the GP-coupled spectral instanton.

Eleven fresh processes are not required: each solve is deterministic, so
the eleven wall times are eleven calls in one process with the thread
pins set. The bootstrap resamples those wall times.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "gpr_optim" / "instanton" / "spectral"))

from gpr_optim.instanton.cbe import REFERENCE, analytic_hessian, load  # noqa: E402
from gpr_optim.instanton.solve import solve_cbe  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
LIB = Path(__file__).resolve().parent / "libcbe.so"
OUT = Path(
    os.environ.get("INSTANTON_GP_OUT", str(Path(__file__).resolve().parent / "out"))
)
MASSES_NOTE = "set in cbe.py"


def bootstrap(samples, seed=0):
    samples = np.asarray(samples, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, samples.size, size=(100000, samples.size))
    medians = np.median(samples[draws], axis=1)
    return {
        "median": float(np.median(samples)),
        "low": float(np.quantile(medians, 0.025)),
        "high": float(np.quantile(medians, 0.975)),
        "n": int(samples.size),
        "seed": seed,
        "resamples": 100000,
    }


def prepare():
    raw = load(LIB)
    x_ts = np.loadtxt(DATA / "cbe_saddle_x.txt")
    e_ts = float(np.loadtxt(DATA / "cbe_saddle_e.txt"))
    h_ts = analytic_hessian(raw, x_ts)[0]
    from gpr_optim.instanton.cbe import MASSES

    return raw, MASSES, x_ts, e_ts, h_ts


def one(raw, masses, x_ts, e_ts, h_ts, temperature, use_gp):
    t0 = time.perf_counter()
    result = solve_cbe(raw, masses, temperature, x_ts, e_ts, h_ts, use_gp)
    result["wall_seconds"] = time.perf_counter() - t0
    ref = REFERENCE[float(temperature)]
    result["reference"] = ref
    result["relative_error"] = abs(result["kappa"] - ref) / ref
    return result


def campaign(replicates=11):
    raw, masses, x_ts, e_ts, h_ts = prepare()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for temperature in (300.0, 150.0):
        for use_gp, name in ((False, "spectral"), (True, "spectral_gp")):
            key = f"{name}_{int(temperature)}"
            runs = []
            for i in range(replicates):
                rec = one(raw, masses, x_ts, e_ts, h_ts, temperature, use_gp)
                runs.append(rec)
                print(
                    key,
                    i,
                    f"{rec['wall_seconds']:.3f}",
                    rec["calls"]["hessian"],
                    f"{rec['kappa']:.8f}",
                    f"{rec['relative_error']:.3e}",
                    flush=True,
                )
            walls = [r["wall_seconds"] for r in runs]
            summary[key] = {
                "temperature": temperature,
                "method": name,
                "kappa": runs[0]["kappa"],
                "log_kappa": runs[0]["log_kappa"],
                "action": runs[0]["action"],
                "residual": runs[0]["residual"],
                "relative_error": runs[0]["relative_error"],
                "reference": runs[0]["reference"],
                "calls": runs[0]["calls"],
                "tail": runs[0]["tail"],
                "wall_seconds": bootstrap(walls),
                "walls": walls,
            }
            (OUT / f"{key}.json").write_text(json.dumps(summary[key], indent=2) + "\n")
    (OUT / "cbe_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        raw, masses, x_ts, e_ts, h_ts = prepare()
        temperature = float(sys.argv[2])
        use_gp = sys.argv[3] == "gp"
        print(
            json.dumps(
                one(raw, masses, x_ts, e_ts, h_ts, temperature, use_gp), indent=2
            )
        )
    else:
        campaign(int(sys.argv[1]) if len(sys.argv) > 1 else 11)
