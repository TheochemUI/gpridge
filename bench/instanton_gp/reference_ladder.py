#!/usr/bin/env python3
"""Bead reference ladder for ln κ of malonaldehyde, GFN2-xTB at 100 K.

The reference is the half-ring instanton of N beads, computed for doubling
N and extrapolated to N → ∞. It shares the potential, the SCC accuracy,
the Hessian step and the saddle with the spectral run (bench/instanton_gp/runs/run10/logs/inputs),
but not the discretisation: beads and Richardson extrapolation instead of a
cosine series and a Galerkin residual. Its error budget fixes the
acceptance bar of run 10 before the spectral run starts.

Rungs. N0 is the smallest power of two with β ω_max / N0 ≤ 1, a bead
spacing that resolves the period of the fastest saddle mode. Each rung
starts from the previous one, resampled spectrally onto twice the beads,
or from the run 9 K=56 orbit at τ_k = k β / N for the first rung. Newton
on the folded ring (bead/banded.py) runs with a frozen Jacobian while the
residual falls, then with the five-point Hessians of the current ring.
The rung is converged when a step with fresh Hessians no longer lowers
the residual, which is the noise floor of the gradient. Those Hessians
give the rate.

Extrapolation. The bead error expands in even powers of 1/N, so
R1 = (4 L(2N) - L(N)) / 3 and R2 = (16 R1(2N) - R1(N)) / 15 remove the
N^-2 and N^-4 terms. Doubling stops once the last two orders of the
plain ladder round to 2 and the last R2 step is no smaller than the one
before it: the R2 sequence has reached its noise floor. The reference is
the last R2, and its remainder is the larger of the last two R2 steps.

Per-rung terms, measured at the top rung:
  Hessian step:   rates at h*/2 and 2 h*, saddle Hessian included;
  SCC accuracy:   rates at η/10 and η/100, ring and saddle converged again;
  Newton:         the rate after one more true Newton step.
Each term is the largest deviation from the rate at (h*, η). R2 weighs
its three rungs by (1, -20, 64)/45, so a per-rung error enters at most
85/45 times. The bar is

  U_ref = R2 remainder + (85/45) (Hessian step + SCC accuracy + Newton).

Reproduction, from the repository root (eight logical CPUs, about 37 min):

    python3 bench/instanton_gp/reference_ladder.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

# BLAS reads its thread count when numpy first loads it.
for _name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
sys.path[:0] = [
    os.path.join(ROOT, "python"),
    os.path.join(ROOT, "python", "gpr_optim", "instanton", "spectral"),
    HERE,
]

import arrays  # noqa: E402
import provenance  # noqa: E402
from gpr_optim.instanton import fdstep  # noqa: E402
from gpr_optim.instanton.bead import banded  # noqa: E402
from gpr_optim.instanton.bead.ring import Ring  # noqa: E402
from gpr_optim.instanton.gfn2 import GFN2Pool  # noqa: E402
from run10_inputs import refine_saddle  # noqa: E402
from gpr_optim.instanton.spectral.spectral import _eckart_basis, cosine_path, ts_terms  # noqa: E402

INPUTS = os.path.join(HERE, "runs", "run10", "logs")
SEED = os.path.join(HERE, "runs", "run9", "logs", "paths.json")
OUT = os.path.join(HERE, "data", "malo-bead-reference.json")
LOG = os.path.join(HERE, "runs", "run10", "logs", "reference.txt")
# R2 = (L(N) - 20 L(2N) + 64 L(4N)) / 45.
R2_WEIGHTS = (1.0 / 45.0, -20.0 / 45.0, 64.0 / 45.0)
BEAD_ORDER = 2
# One and two decades below the run accuracy.
SCC_PROBES = (0.1, 0.01)
# Half and twice the run step.
STEP_PROBES = (0.5, 2.0)


def log(text):
    print(text, flush=True)
    with open(LOG, "a") as handle:
        handle.write(text + "\n")


def load_inputs():
    z = arrays.load(os.path.join(INPUTS, "inputs-arrays.json"))
    meta = json.load(open(os.path.join(INPUTS, "inputs.json")))
    return {
        "x_ts": z["x_ts"],
        "e_ts": float(z["e_ts"]),
        "h_ts": z["h_ts"],
        "masses": z["masses"],
        "step": float(z["step"]),
        "accuracy": float(z["scc_accuracy"]),
        "beta": float(z["beta"]),
        "symbols": json.load(open(os.path.join(HERE, "data", "malo.json")))["symbols"],
        "eta": float(meta["eta"]),
        "temperature_K": float(meta["temperature_K"]),
        "kb": float(meta["kb"]),
    }


def saddle_terms(x_ts, e_ts, h_ts, masses, beta):
    info = ts_terms(x_ts, h_ts, masses, beta)
    q, log_i, _ = _eckart_basis(x_ts, masses)
    inv = 1.0 / np.sqrt(masses)
    p = np.eye(x_ts.size) - q @ q.T
    top = float(
        np.max(np.linalg.eigvalsh(p @ (inv[:, None] * h_ts * inv[None, :]) @ p))
    )
    return {
        "e_ts": float(e_ts),
        "log_2sinh": info["log_2sinh"],
        "log_det_I": float(log_i),
        "unstable": info["unstable"],
        "omega_max": math.sqrt(top),
    }


def first_rung(beta, omega_max):
    return 2 ** math.ceil(math.log2(beta * omega_max))


def seed_frames(coeff, beta, n):
    tau = np.arange(n // 2 + 1) * beta / n
    frames, _ = cosine_path(coeff, beta, tau)
    return frames


def converge(raw, u, hs, beta, masses, step):
    """Chord Newton, refreshing the Hessians whenever a frozen Jacobian stops."""
    calls = []
    fresh = hs is None
    if fresh:
        hs = fdstep.hessians(raw, u, step, 5)
    while True:
        u, energy, gpot, hist = banded.chord_newton(raw, u, beta, masses, hs)
        calls.append({"fresh_jacobian": fresh, "steps": hist})
        moved = any(row.get("accepted") for row in hist)
        if fresh and not moved:
            return u, energy, gpot, hs, calls
        hs = fdstep.hessians(raw, u, step, 5)
        fresh = True


def newton_trial(u, gpot, hs, beta, masses):
    """The ring after one Newton step with the Jacobian ``hs``, without a test."""
    ring = Ring(u, beta, masses)
    de, oe = ring.even_blocks(hs)
    rhs = -ring.even_vector(ring.gradient(gpot))
    dy = banded.pinned_step(de, oe, rhs, banded.bead_gauge(u[0], masses))
    return u + ring.from_even(dy)


def ladder(values):
    lv = np.asarray(values, dtype=np.float64)
    steps = lv[:-1] - lv[1:]
    orders = [
        math.log2(abs(steps[j] / steps[j + 1])) if steps[j + 1] != 0.0 else math.inf
        for j in range(steps.size - 1)
    ]
    r1 = (4.0 * lv[1:] - lv[:-1]) / 3.0
    r2 = (16.0 * r1[1:] - r1[:-1]) / 15.0
    r2_steps = r2[1:] - r2[:-1]
    asymptotic = len(orders) >= 2 and all(round(o) == BEAD_ORDER for o in orders[-2:])
    floor = r2_steps.size >= 2 and abs(r2_steps[-1]) >= abs(r2_steps[-2])
    return {
        "steps": steps.tolist(),
        "orders": orders,
        "r1": r1.tolist(),
        "r2": r2.tolist(),
        "r2_steps": r2_steps.tolist(),
        "asymptotic": bool(asymptotic),
        "floor": bool(floor),
        "stop": bool(asymptotic and floor),
    }


def rung_record(rate, u, gpot, beta, masses, newton, gradients, seconds):
    out = dict(rate)
    out["residual"] = Ring(u, beta, masses).max_mw_gradient(gpot)
    out["newton"] = newton
    out["gradients"] = int(gradients)
    out["seconds"] = float(seconds)
    return out


def write(summary):
    with open(OUT, "w") as handle:
        json.dump(summary, handle, indent=1)


def main():
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    open(LOG, "w").close()
    record = provenance.record()
    inp = load_inputs()
    beta, masses, step = inp["beta"], inp["masses"], inp["step"]
    ts = saddle_terms(inp["x_ts"], inp["e_ts"], inp["h_ts"], masses, beta)
    n0 = first_rung(beta, ts["omega_max"])
    with open(SEED) as handle:
        coeff = np.asarray(json.load(handle)["k56"])
    pool = GFN2Pool(inp["symbols"], accuracy=inp["accuracy"])
    log(
        f"beta {beta:.6f}  omega_max {ts['omega_max']:.6e}  N0 {n0}  step {step:.6e}  a {inp['accuracy']:g}"
    )

    summary = {
        "description": (
            "Half-ring bead instanton ladder for ln kappa of malonaldehyde, GFN2-xTB through tblite "
            "at 100 K, with its Richardson extrapolation and error budget. run10_case.py reads its "
            "reference and bar."
        ),
        "system": {
            "molecule": "malonaldehyde",
            "symbols": inp["symbols"],
            "method": "GFN2-xTB",
            "temperature_K": inp["temperature_K"],
            "kb": inp["kb"],
            "beta": beta,
            "scc_accuracy": inp["accuracy"],
            "eta": inp["eta"],
            "hessian": {"stencil": 5, "step": step},
        },
        "inputs": "bench/instanton_gp/runs/run10/logs/inputs-arrays.json",
        "seed": "bench/instanton_gp/runs/run9/logs/paths.json k56",
        "saddle": ts,
        "first_rung": {
            "N": n0,
            "rule": "smallest power of two with beta omega_max / N <= 1",
        },
        "provenance": record,
        "rungs": [],
        "complete": False,
    }

    u = seed_frames(coeff, beta, n0)
    hs = None
    n = n0
    while True:
        t0, c0 = time.perf_counter(), pool.calls
        u, energy, gpot, hs, newton = converge(pool.raw, u, hs, beta, masses, step)
        rate = banded.rate(
            u, energy, hs, beta, masses, ts["e_ts"], ts["log_2sinh"], ts["log_det_I"]
        )
        row = rung_record(
            rate,
            u,
            gpot,
            beta,
            masses,
            newton,
            pool.calls - c0,
            time.perf_counter() - t0,
        )
        summary["rungs"].append(row)
        lad = ladder([r["ln"] for r in summary["rungs"]])
        summary["ladder"] = lad
        write(summary)
        log(
            f"N {n:6d}  ln {row['ln']:.12f}  residual {row['residual']:.3e}  "
            f"signs {row['sign_even']:+d}{row['sign_odd']:+d}  phase {row['phase_eigenvalue']:.2e}  "
            f"gradients {row['gradients']}  {row['seconds']:.1f} s"
        )
        if lad["r2_steps"]:
            log(
                f"   orders {['%.3f' % o for o in lad['orders']]}  R2 steps {['%.3e' % s for s in lad['r2_steps']]}"
            )
        if lad["stop"]:
            break
        u, hs = banded.resample(u, hs, n + 1)
        n *= 2

    top = {
        "N": n,
        "u": u,
        "energy": energy,
        "gpot": gpot,
        "hs": hs,
        "ln": summary["rungs"][-1]["ln"],
    }
    probes = {}

    t0, c0 = time.perf_counter(), pool.calls
    rows = []
    for factor in STEP_PROBES:
        h = factor * step
        hs_h = fdstep.hessians(pool.raw, u, h, 5)
        hts_h = fdstep.hessians(pool.raw, inp["x_ts"][None, :], h, 5)[0]
        ts_h = saddle_terms(inp["x_ts"], ts["e_ts"], hts_h, masses, beta)
        r = banded.rate(
            u,
            energy,
            hs_h,
            beta,
            masses,
            ts_h["e_ts"],
            ts_h["log_2sinh"],
            ts_h["log_det_I"],
        )
        rows.append(
            {
                "factor": factor,
                "step": h,
                "ln": r["ln"],
                "log_2sinh": ts_h["log_2sinh"],
                "minus_run": r["ln"] - top["ln"],
            }
        )
        log(
            f"probe step {factor:g} h*  ln {r['ln']:.12f}  minus run {r['ln'] - top['ln']:+.3e}"
        )
    probes["step"] = {
        "rows": rows,
        "term": max(abs(r["minus_run"]) for r in rows),
        "gradients": pool.calls - c0,
        "seconds": time.perf_counter() - t0,
    }

    t0, c0 = time.perf_counter(), pool.calls
    trial = newton_trial(u, gpot, hs, beta, masses)
    e_t, g_t, _ = pool.raw(trial, 1)
    hs_t = fdstep.hessians(pool.raw, trial, step, 5)
    r = banded.rate(
        trial, e_t, hs_t, beta, masses, ts["e_ts"], ts["log_2sinh"], ts["log_det_I"]
    )
    probes["newton"] = {
        "ln": r["ln"],
        "minus_run": r["ln"] - top["ln"],
        "term": abs(r["ln"] - top["ln"]),
        "residual_before": Ring(u, beta, masses).max_mw_gradient(gpot),
        "residual_after": Ring(trial, beta, masses).max_mw_gradient(g_t),
        "step_max": float(np.max(np.abs(trial - u))),
        "gradients": pool.calls - c0,
        "seconds": time.perf_counter() - t0,
    }
    log(f"probe newton  ln {r['ln']:.12f}  minus run {r['ln'] - top['ln']:+.3e}")
    pool.close()

    t0 = time.perf_counter()
    rows = []
    calls = 0
    for factor in SCC_PROBES:
        acc = factor * inp["accuracy"]
        probe_pool = GFN2Pool(inp["symbols"], accuracy=acc)
        x_a, e_a, _g_a, h_a, saddle_hist = refine_saddle(
            probe_pool.raw, inp["x_ts"], masses, step
        )
        ts_a = saddle_terms(x_a, e_a, h_a, masses, beta)
        u_a, en_a, g_a, hs_a, newton_a = converge(
            probe_pool.raw, u, hs, beta, masses, step
        )
        r = banded.rate(
            u_a,
            en_a,
            hs_a,
            beta,
            masses,
            ts_a["e_ts"],
            ts_a["log_2sinh"],
            ts_a["log_det_I"],
        )
        calls += probe_pool.calls
        probe_pool.close()
        rows.append(
            {
                "factor": factor,
                "accuracy": acc,
                "ln": r["ln"],
                "minus_run": r["ln"] - top["ln"],
                "saddle_energy_minus_run": ts_a["e_ts"] - ts["e_ts"],
                "log_2sinh_minus_run": ts_a["log_2sinh"] - ts["log_2sinh"],
                "ring_shift_max": float(np.max(np.abs(u_a - u))),
                "residual": Ring(u_a, beta, masses).max_mw_gradient(g_a),
                "newton": newton_a,
                "saddle_newton": saddle_hist,
            }
        )
        log(
            f"probe accuracy {acc:g}  ln {r['ln']:.12f}  minus run {r['ln'] - top['ln']:+.3e}"
        )
    probes["scc"] = {
        "rows": rows,
        "term": max(abs(r["minus_run"]) for r in rows),
        "gradients": calls,
        "seconds": time.perf_counter() - t0,
    }

    lad = summary["ladder"]
    r2 = lad["r2"][-1]
    remainder = max(abs(s) for s in lad["r2_steps"][-2:])
    amplification = sum(abs(w) for w in R2_WEIGHTS)
    per_rung = probes["step"]["term"] + probes["scc"]["term"] + probes["newton"]["term"]
    bar = remainder + amplification * per_rung
    summary["probes"] = probes
    summary["probe_rung"] = top["N"]
    summary["reference"] = {
        "ln": r2,
        "kappa": math.exp(r2),
        "rungs": [r["N"] for r in summary["rungs"][-3:]],
    }
    summary["budget"] = {
        "r2_remainder": remainder,
        "step": probes["step"]["term"],
        "scc": probes["scc"]["term"],
        "newton": probes["newton"]["term"],
        "amplification": amplification,
        "total": bar,
    }
    summary["bar"] = bar
    summary["complete"] = True
    record["finished"] = provenance.now()
    write(summary)
    log(
        f"reference ln {r2:.12f}  kappa {math.exp(r2):.6f}  bar {bar:.3e}  "
        f"(remainder {remainder:.3e}, step {probes['step']['term']:.3e}, "
        f"scc {probes['scc']['term']:.3e}, newton {probes['newton']['term']:.3e})"
    )


if __name__ == "__main__":
    main()
