#!/usr/bin/env python3
"""Run 10 inputs: the SCC accuracy, the gradient noise, the Hessian step and the saddle.

SCC accuracy. tblite stops the SCC once the energy change is below
1e-6 a Eh and the density change below 2e-5 a (xtb_singlepoint, tblite
0.8.0), so every threshold scales with the accuracy a. The gradient error
is first order in the density error and scales the same way. At the
library default a = 1 the gradient is tested to 1e-6 Eh/Bohr. Run 10 sets
a = η, the residual tolerance, so the SCC thresholds are η times their
defaults. No property of the molecule enters that choice.

Hessian step. The five-point stencil error is at most h^4 G5 / 30 + 1.5 δ / h
(fdstep), least at h* = (11.25 δ / G5)^(1/5). G5 is the largest fifth
derivative of a gradient component, read from a halving ladder of
five-point Hessians. The ladder starts at h0 = L/4, where the outer stencil
point 2 h0 moves an atom half the shortest bond L. δ is the ECnoise level of
the gradient at a = η. Its sampling starts at the smallest step of the
ladder that is still in the fourth-order regime. Both are measured at the
saddle and at five beads of the run 9 K=56 orbit, at τ/β = 0, 1/8, 1/4, 3/8
and 1/2.

Saddle. data/malo_saddle_x.txt was converged with another evaluator.
Newton steps on the internal coordinates, with the five-point Hessian at
h*, run until the gradient stops decreasing. The energy, gradient and
Hessian of the final point are written to bench/instanton_gp/runs/run10/logs/inputs-arrays.json.

Reproduction, from the repository root:

    python3 bench/instanton_gp/run10_inputs.py
"""

from __future__ import annotations

import json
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
sys.path[:0] = [
    os.path.join(HERE, "..", "..", "python"),
    os.path.join(HERE, "..", "..", "python", "gpr_optim", "instanton", "spectral"),
    HERE,
]

import arrays  # noqa: E402
import provenance  # noqa: E402
from gpr_optim.instanton import fdstep  # noqa: E402
from gpr_optim.instanton.gfn2 import GFN2Pool  # noqa: E402
from gpr_optim.instanton.spectral.spectral import _eckart_basis, cosine_path, ts_terms  # noqa: E402

DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "runs", "run10", "logs")
# CODATA 2018: k / E_h. Tiesinga, Mohr, Newell, Taylor, Rev. Mod. Phys. 93, 025010 (2021).
KB = 3.166811563e-6
TEMPERATURE = 100.0
# Residual tolerance of the instanton search, max |r| / sqrt(m) in Hartree/Bohr.
ETA = 1e-6
SCC_ACCURACY = ETA
MACHINE_EPS = 2.0**-52
# Times of the noise and G5 sample beads, as fractions of β.
SAMPLE_TAU = (0.0, 0.125, 0.25, 0.375, 0.5)
NOISE_SEED = 0


def shortest_bond(x):
    pos = np.asarray(x, dtype=np.float64).reshape(-1, 3)
    dist = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(dist, np.inf)
    return float(np.min(dist))


def sample_points(x_ts, coeff, beta):
    beads, _ = cosine_path(coeff, beta, np.asarray(SAMPLE_TAU) * beta)
    return np.vstack([np.asarray(x_ts)[None, :], beads])


def internal_basis(x, masses):
    """Orthonormal mass-weighted basis of the complement of the Eckart directions."""
    q, _log_i, _ev = _eckart_basis(x, masses)
    full, _ = np.linalg.qr(np.hstack([q, np.eye(x.size)]))
    return full[:, q.shape[1] : x.size]


def refine_saddle(raw, x, masses, step):
    """Newton on the internal coordinates until the gradient stops decreasing."""
    x = np.array(x, dtype=np.float64, copy=True)
    inv = 1.0 / np.sqrt(masses)
    energy, grad, _ = raw(x[None, :], 1)
    energy, grad = float(energy[0]), grad[0]
    hist = []
    while True:
        hess = fdstep.hessians(raw, x[None, :], step, 5)[0]
        basis = internal_basis(x, masses)
        hw = inv[:, None] * hess * inv[None, :]
        gw = grad * inv
        dy = -basis @ np.linalg.solve(basis.T @ hw @ basis, basis.T @ gw)
        trial = x + dy * inv
        e_t, g_t, _ = raw(trial[None, :], 1)
        gmax = float(np.max(np.abs(grad)))
        t_max = float(np.max(np.abs(g_t[0])))
        row = {
            "grad_max": gmax,
            "trial_grad_max": t_max,
            "step_max": float(np.max(np.abs(trial - x))),
            "energy": energy,
            "trial_energy": float(e_t[0]),
        }
        # A relative drop below sqrt(machine epsilon) is not a decrease.
        if t_max < gmax * (1.0 - np.sqrt(MACHINE_EPS)):
            row["accepted"] = True
            hist.append(row)
            x, energy, grad = trial, float(e_t[0]), g_t[0]
            continue
        row["accepted"] = False
        hist.append(row)
        return x, energy, grad, hess, hist


def main():
    os.makedirs(OUT, exist_ok=True)
    record = provenance.record()
    meta = json.loads(open(os.path.join(DATA, "malo.json")).read())
    x_file = np.loadtxt(os.path.join(DATA, "malo_saddle_x.txt"))
    e_file = float(np.loadtxt(os.path.join(DATA, "malo_saddle_e.txt")))
    beta = 1.0 / (KB * TEMPERATURE)
    with open(os.path.join(HERE, "runs", "run9", "logs", "paths.json")) as handle:
        coeff = np.asarray(json.load(handle)["k56"])
    points = sample_points(x_file, coeff, beta)
    length = shortest_bond(x_file)
    pool = GFN2Pool(meta["symbols"], accuracy=SCC_ACCURACY)
    masses = pool.masses

    t0 = time.perf_counter()
    g5, g5_rows = fdstep.fifth_derivative(pool.raw, points, length / 4.0)
    g5_calls = pool.calls
    g5_s = time.perf_counter() - t0
    clean_step = min(row["steps"][row["clean"][-1]] for row in g5_rows)

    t1 = time.perf_counter()
    delta, noise_rows = fdstep.gradient_noise(pool.raw, points, clean_step, NOISE_SEED)
    noise_calls = pool.calls - g5_calls
    noise_s = time.perf_counter() - t1
    step = fdstep.optimal_step(delta, g5)

    t2 = time.perf_counter()
    before = pool.calls
    h_file = fdstep.hessians(pool.raw, x_file[None, :], step, 5)[0]
    x_ts, e_ts, g_ts, h_ts, saddle_hist = refine_saddle(pool.raw, x_file, masses, step)
    saddle_calls = pool.calls - before
    saddle_s = time.perf_counter() - t2
    pool.close()

    ts_file = ts_terms(x_file, h_file, masses, beta)
    ts_ref = ts_terms(x_ts, h_ts, masses, beta)
    _q, log_i_file, _ = _eckart_basis(x_file, masses)
    _q, log_i_ref, _ = _eckart_basis(x_ts, masses)
    arrays.save(
        os.path.join(OUT, "inputs-arrays.json"),
        {
            "x_ts": x_ts,
            "e_ts": e_ts,
            "g_ts": g_ts,
            "h_ts": h_ts,
            "masses": masses,
            "step": step,
            "scc_accuracy": SCC_ACCURACY,
            "beta": beta,
        },
    )
    record["finished"] = provenance.now()
    summary = {
        "provenance": record,
        "eta": ETA,
        "scc_accuracy": SCC_ACCURACY,
        "kb": KB,
        "temperature_K": TEMPERATURE,
        "beta": beta,
        "sample_tau_over_beta": list(SAMPLE_TAU),
        "sample_orbit": "bench/instanton_gp/runs/run9/logs/paths.json k56",
        "shortest_bond": length,
        "g5": {
            "value": g5,
            "h0": length / 4.0,
            "rows": g5_rows,
            "gradients": int(g5_calls),
            "seconds": g5_s,
        },
        "noise": {
            "value": delta,
            "start_spacing": clean_step,
            "seed": NOISE_SEED,
            "rows": noise_rows,
            "gradients": int(noise_calls),
            "seconds": noise_s,
        },
        "step": {
            "value": step,
            "truncation_bound": step**4 * g5 / 30.0,
            "noise_bound": 1.5 * delta / step,
        },
        "saddle": {
            "file_energy": e_file,
            "energy": e_ts,
            "energy_minus_file": e_ts - e_file,
            "file_grad_max": saddle_hist[0]["grad_max"],
            "grad_max": float(np.max(np.abs(g_ts))),
            "grad_mw_max": float(np.max(np.abs(g_ts / np.sqrt(masses)))),
            "displacement_max": float(np.max(np.abs(x_ts - x_file))),
            "newton": saddle_hist,
            "log_2sinh_file": ts_file["log_2sinh"],
            "log_2sinh": ts_ref["log_2sinh"],
            "log_det_I_file": log_i_file,
            "log_det_I": log_i_ref,
            "unstable": ts_ref["unstable"],
            "gradients": int(saddle_calls),
            "seconds": saddle_s,
        },
    }
    with open(os.path.join(OUT, "inputs.json"), "w") as handle:
        json.dump(summary, handle, indent=1)
    print(
        json.dumps(
            {
                "g5": g5,
                "delta": delta,
                "step": step,
                "start_spacing": clean_step,
                "saddle_grad_max": summary["saddle"]["grad_max"],
                "file_grad_max": summary["saddle"]["file_grad_max"],
                "d_log_2sinh": ts_ref["log_2sinh"] - ts_file["log_2sinh"],
                "e_ts": e_ts,
                "e_minus_file": e_ts - e_file,
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main()
