#!/usr/bin/env python3
"""Reactant-side cosine orbit on H + CO + 8 waters, GFN2.

No saddle search. The orbit is a small cosine along the incoming H--C
direction of the unrelaxed probe geometry. Both solvers use the same K,
the same Hill cutoff and the same backend.

The GP path uses the analytic posterior Hessian for Newton and for the
Hill matrix. The reactant Hessian is the quadratic mean, counted apart
from the final true-Hessian check on the converged (or last) orbit.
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
    _scatter_fold,
    _unique_fold,
    fluctuation_samples,
    initial_coefficients,
    kinetic_integrals,
)
from gpr_optim.instanton.gate import Gate  # noqa: E402
from gpr_optim.instanton.gfn2 import GFN2  # noqa: E402
from gpr_optim.instanton.solve import TruePotential  # noqa: E402
from bench.instanton_gp.saddle_hco import build  # noqa: E402

KB = 3.1668152e-6


def _rate(coeff, beta, masses, w, frames, energy, e_ref):
    kinetic, b_int = kinetic_integrals(coeff, beta, masses)
    phase = 0.5 * np.log(2.0 * np.pi * max(b_int, 1e-30))
    action = float(np.sum(energy - e_ref) * (beta / frames.shape[0]) + kinetic)
    hill = hill_log_ratio(w, beta, n_remove=1, modes=16)
    logk = float(hill["raw"] + phase - action)
    with np.errstate(over="ignore"):
        kappa = float(np.exp(logk))
    if not np.isfinite(kappa):
        kappa = None
    return kappa, logk, action, float(hill["raw"])


def _mass_weight(hess, masses):
    inv = 1.0 / np.sqrt(masses)
    return inv[None, :, None] * hess * inv[None, None, :]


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
    mode = np.zeros_like(x0)
    mode[2] = 1.0
    masses = pes.masses
    beta = 1.0 / (KB * 100.0)
    t0 = time.perf_counter()
    seed_hessian = 0
    hessian_seed = 0.0
    hess = np.zeros((x0.size, x0.size))
    if use_gp:
        e_ref, g0, _ = raw(x0[None, :], 1)
    else:
        e_ref, _, _ = raw(x0[None, :], 0)
        g0 = None
    if use_gp:
        # Quadratic mean at the reactant. Not a Newton Hessian.
        d = x0.size
        eye = np.eye(d)
        step = 1e-3
        t_h = time.perf_counter()
        for a in range(d):
            _, gp, _ = raw((x0 + step * eye[a])[None, :], 1)
            _, gm, _ = raw((x0 - step * eye[a])[None, :], 1)
            hess[:, a] = (gp[0] - gm[0]) / (2.0 * step)
        hess = 0.5 * (hess + hess.T)
        hessian_seed = time.perf_counter() - t_h
        seed_hessian = 1
    coeff = initial_coefficients(x0, mode, masses, beta, 0.15, 4)
    dummy = CallCounter()
    if use_gp:
        gate = Gate(
            raw, x0, float(e_ref[0]), g0[0], hess, masses,
            tau=1e-4, tau_h=10.0, hess_step=1e-3, budget=48,
        )
        driver = gate.pes
    else:
        bare = TruePotential(raw, step=1e-3)
        driver = bare.pes
        gate = None
    coeff, hist = newton_cc(coeff, beta, masses, driver, dummy, 1e-5, 4, 0.1, dealias_M(4))
    print("newton", hist[-1], file=sys.stderr, flush=True)
    nq = 48
    stats = None
    if use_gp:
        after_newton = gate.as_dict()
        w, frames = fluctuation_samples(coeff, beta, masses, gate.pes, dummy, nq)
        energy = np.asarray(gate.true_energies(frames), dtype=np.float64)
        uniq, _, _ = _unique_fold(frames)
        stats, true_h, _ = gate.hessian_check(uniq)
        w_true = _mass_weight(_scatter_fold(true_h, nq), masses)
        calls = gate.as_dict()
        calls["after_newton"] = after_newton
        calls["seed_hessian"] = seed_hessian
        calls["seed_gradient"] = 1
        calls["hessian"] += seed_hessian
        calls["gradient"] += 1
        calls["energy"] += 1
        calls["gradient_evaluations"] = calls["gradient"] + calls["displaced_gradients"]
        # The seed finite difference is 2*d displaced gradients and was not
        # counted by the gate. d = 81.
        calls["displaced_gradients"] += 2 * x0.size
        calls["gradient_evaluations"] = calls["gradient"] + calls["displaced_gradients"]
        calls["hessian_check"] = stats
    else:
        w, frames = fluctuation_samples(coeff, beta, masses, driver, dummy, nq)
        energy, _, _ = raw(frames, 0)
        w_true = None
        calls = bare.as_dict()
        calls["seed_hessian"] = 0
        # raw() above is outside TruePotential, so count the action energies.
        calls["energy"] += len(energy)
    kappa, logk, action, raw_term = _rate(coeff, beta, masses, w, frames, energy, float(e_ref[0]))
    kappa_true_orbit = None
    raw_true_orbit = None
    if use_gp:
        kappa_true_orbit, _, _, raw_true_orbit = _rate(
            coeff, beta, masses, w_true, frames, energy, float(e_ref[0])
        )
    wall = time.perf_counter() - t0
    return {
        "use_gp": use_gp,
        "K": 4,
        "kappa": kappa,
        "log_kappa": logk,
        "action": action,
        "raw": raw_term,
        "kappa_true_orbit": kappa_true_orbit,
        "raw_true_orbit": raw_true_orbit,
        "residual": hist[-1]["residual"],
        "history": hist,
        "hessian_check": stats,
        "calls": calls,
        "wall_seconds": wall,
        "gfn2_seconds": clock["gfn2"],
        "gp_overhead_seconds": wall - clock["gfn2"],
        "seed_hessian_seconds": hessian_seed,
        "n_atoms": len(symbols),
    }


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "bare"
    print(json.dumps(one(kind == "gp")))
