#!/usr/bin/env python3
"""Reactant-side cosine orbit on H + CO + 8 waters, GFN2.

No saddle search. The orbit is a small cosine along the incoming H--C
direction of the unrelaxed probe geometry. Both solvers use the same K,
the same Hill cutoff and the same backend, so the kappa comparison is the
Hessian count and the wall time on a surface whose Hessian costs about a second.
"""

from __future__ import annotations

import json
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "python"))
sys.path.insert(0, os.path.join(_ROOT, "python", "gpr_optim", "instanton", "spectral"))
sys.path.insert(0, _ROOT)

from cc_galerkin import dealias_M, newton_cc  # noqa: E402
from hill import hill_log_ratio  # noqa: E402
from spectral import (  # noqa: E402
    CallCounter,
    fluctuation_samples,
    initial_coefficients,
    kinetic_integrals,
    cosine_path,
)
from gpr_optim.instanton.gate import Gate  # noqa: E402
from gpr_optim.instanton.gfn2 import GFN2, MASS  # noqa: E402
from gpr_optim.instanton.solve import TruePotential  # noqa: E402
from bench.instanton_gp.saddle_hco import build  # noqa: E402

KB = 3.1668152e-6


def masses_of(symbols):
    out = []
    for symbol in symbols:
        key = "D" if symbol == "H" and False else symbol
        out.extend([MASS[key]] * 3)
    return np.asarray(out, dtype=np.float64)


def kappa_of(coeff, beta, masses, w, frames, energy, e_ref):
    kinetic, b_int = kinetic_integrals(coeff, beta, masses)
    phase = 0.5 * np.log(2.0 * np.pi * max(b_int, 1e-30))
    action = float(np.sum(energy - e_ref) * (beta / frames.shape[0]) + kinetic)
    hill = hill_log_ratio(w, beta, n_remove=1, modes=16)
    logk = hill["raw"] + phase - action
    return float(np.exp(logk)), float(logk)


def one(use_gp):
    atoms = build(8, h_distance=1.9)
    symbols = atoms.get_chemical_symbols()
    pes = GFN2(symbols, uhf=1, step=1e-3)
    clock = {"gfn2": 0.0}
    real = pes.raw

    def raw(x, deriv):
        t0 = time.perf_counter()
        out = real(x, deriv)
        clock["gfn2"] += time.perf_counter() - t0
        return out

    x0 = atoms.positions.reshape(-1)
    # A displacement of the incoming hydrogen along z. Not a saddle mode.
    mode = np.zeros_like(x0)
    mode[2] = 1.0
    masses = pes.masses
    beta = 1.0 / (KB * 100.0)
    t0 = time.perf_counter()
    e_ref, _, _ = raw(x0[None, :], 0)
    # Quadratic mean needs a Hessian. One true Hessian at the reactant.
    d = x0.size
    eye = np.eye(d)
    step = 1e-3
    hess = np.empty((d, d))
    t_h = time.perf_counter()
    _, g0, _ = raw(x0[None, :], 1)
    for a in range(d):
        _, gp, _ = raw((x0 + step * eye[a])[None, :], 1)
        _, gm, _ = raw((x0 - step * eye[a])[None, :], 1)
        hess[:, a] = (gp[0] - gm[0]) / (2.0 * step)
    hess = 0.5 * (hess + hess.T)
    hessian_seed = time.perf_counter() - t_h
    coeff = initial_coefficients(x0, mode, masses, beta, 0.15, 4)
    dummy = CallCounter()
    if use_gp:
        gate = Gate(raw, x0, float(e_ref[0]), g0[0], hess, masses, tau=1e-4, tau_h=10.0, budget=32)
        driver = gate.pes
    else:
        bare = TruePotential(raw, step=1e-3)
        driver = bare.pes
    coeff, hist = newton_cc(coeff, beta, masses, driver, dummy, 1e-5, 4, 0.1, dealias_M(4))
    if use_gp:
        polish = TruePotential(raw, step=1e-3)
        coeff, hist = newton_cc(coeff, beta, masses, polish.pes, dummy, 1e-5, 2, 0.1, dealias_M(4))
        scorer = polish.pes
    else:
        scorer = bare.pes
    nq = 48
    w, frames = fluctuation_samples(coeff, beta, masses, scorer, dummy, nq)
    energy, _, _ = raw(frames, 0)
    kap, logk = kappa_of(coeff, beta, masses, w, frames, energy, float(e_ref[0]))
    wall = time.perf_counter() - t0
    if use_gp:
        calls = gate.as_dict()
        for key in ("energy", "gradient", "hessian", "displaced_gradients"):
            calls[key] += polish.as_dict()[key]
        calls["gradient_evaluations"] = calls["gradient"] + calls["displaced_gradients"]
        calls["seed_hessian"] = 1
        calls["hessian"] += 1
    else:
        calls = bare.as_dict()
        calls["seed_hessian"] = 1
        calls["hessian"] += 1
    return {
        "use_gp": use_gp,
        "kappa": kap,
        "log_kappa": logk,
        "residual": hist[-1]["residual"],
        "calls": calls,
        "wall_seconds": wall,
        "gfn2_seconds": clock["gfn2"],
        "gp_overhead_seconds": wall - clock["gfn2"],
        "seed_hessian_seconds": hessian_seed,
        "n_atoms": len(symbols),
    }


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "bare"
    print(json.dumps(one(kind == "gp"), indent=2))
