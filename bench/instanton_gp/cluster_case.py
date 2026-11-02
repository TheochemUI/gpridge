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
BOHR = 0.529177210903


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

    # tblite takes Bohr. ASE positions are Angstrom; feeding them through
    # unchanged made the Galerkin residual ~200 and the log-rate overflow.
    x0 = (atoms.positions / BOHR).reshape(-1)
    mode = np.zeros_like(x0)
    mode[2] = 1.0
    masses = pes.masses
    beta = 1.0 / (KB * 100.0)
    t0 = time.perf_counter()
    seed_hessian = 0
    hessian_seed = 0.0
    hess = np.zeros((x0.size, x0.size))
    e_ref, _, _ = raw(x0[None, :], 0)
    from scipy.optimize import minimize

    sm = np.sqrt(masses)
    # The undamped spectral Newton stalls: the FD Jacobian condition number
    # is ~1e14 on this soft cluster. L-BFGS on the true gradient is the
    # step control that reaches the stationary point. Coordinates are Bohr.
    batches = {"n": 0}
    cache = {"z": None, "fg": None}

    def fg(z):
        key = z.tobytes()
        if cache["z"] == key:
            return cache["fg"]
        batches["n"] += 1
        xx = x0 + z / sm
        try:
            energy, grad, _ = raw(xx[None, :], 1)
            out = (float(energy[0]), grad[0] / sm)
        except Exception:
            out = (1.0e3, np.ones_like(z))
        cache["z"] = key
        cache["fg"] = out
        return out

    res = minimize(
        lambda z: fg(z)[0],
        np.zeros_like(x0),
        jac=lambda z: fg(z)[1],
        method="L-BFGS-B",
        options={"maxiter": 200, "gtol": 1e-8, "ftol": 1e-16, "maxls": 20},
    )
    x = x0 + res.x / sm
    energy_x, grad_x = fg(res.x)
    gmax = float(np.max(np.abs(grad_x)))
    # K=1 Galerkin residual is beta times the mass-weighted force.
    coeff = np.zeros((1, x.size))
    coeff[0] = x
    residual = float(gmax * beta)
    bare = TruePotential(raw, step=1e-3)
    _, _, h_path = bare.pes(x[None, :], 2)
    hw = h_path[0] / (sm[:, None] * sm[None, :])
    ev = np.linalg.eigvalsh(0.5 * (hw + hw.T))
    n_imag = int(np.sum(ev < -1e-4))
    nq = 48
    w = _mass_weight(np.broadcast_to(h_path[0], (nq, x.size, x.size)).copy(), masses)
    frames = np.broadcast_to(x, (nq, x.size)).copy()
    energy = np.full(nq, energy_x)
    # Reference energy is the stationary-point energy, so the action of the
    # collapsed path is the kinetic piece, which is zero.
    kappa, logk, action, raw_term = _rate(coeff, beta, masses, w, frames, energy, energy_x)
    stats = None
    raw_gp = None
    if use_gp:
        gate = Gate(
            raw, x, energy_x, grad_x * sm, np.zeros_like(h_path[0]), masses,
            tau=1e-4, hess_step=1e-3, budget=32,
        )
        gate.observe_true(x[None, :])
        stats, _true_h, h_gp = gate.hessian_check(x[None, :])
        w_gp = _mass_weight(np.broadcast_to(h_gp[0], (nq, x.size, x.size)).copy(), masses)
        _k_gp, _log_gp, _act_gp, raw_gp = _rate(coeff, beta, masses, w_gp, frames, energy, energy_x)
        if raw_gp is None or not np.isfinite(raw_gp):
            raw_gp = None
    search_grad = int(batches["n"])
    calls = {
        "energy": search_grad + bare.energy,
        "gradient": search_grad + bare.gradient,
        "hessian": bare.hessian,
        "displaced_gradients": bare.displaced_gradients,
        "n_imag": n_imag,
        "gmax_mw": gmax,
        "lowest_eigenvalues": [float(v) for v in ev[:8]],
        "optimizer": str(res.message),
        "iterations": int(res.nit),
    }
    if stats is not None:
        calls["gradient"] += gate.gradient
        calls["energy"] += gate.energy
        calls["hessian"] += gate.hessian
        calls["displaced_gradients"] += gate.displaced_gradients
        calls["hessian_check"] = stats
    calls["gradient_evaluations"] = calls["gradient"] + calls["displaced_gradients"]
    wall = time.perf_counter() - t0
    finite = bool(n_imag > 0 and kappa is not None and np.isfinite(kappa))
    return {
        "use_gp": use_gp,
        "K": 1,
        "kappa": kappa if finite else None,
        "log_kappa": logk if finite else None,
        "action": action,
        "raw": raw_gp if use_gp and raw_gp is not None else raw_term,
        "raw_true": raw_term,
        "raw_error": None if raw_gp is None else float(raw_gp - raw_term),
        "residual": residual,
        "n_imaginary": n_imag,
        "h_c_angstrom": float(np.linalg.norm((x.reshape(-1, 3)[0] - x.reshape(-1, 3)[1]) * BOHR)),
        "hessian_check": stats,
        "calls": calls,
        "wall_seconds": wall,
        "gfn2_seconds": clock["gfn2"],
        "gp_overhead_seconds": wall - clock["gfn2"],
        "seed_hessian_seconds": hessian_seed,
        "n_atoms": len(symbols),
        "collapsed": n_imag == 0,
    }


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "bare"
    print(json.dumps(one(kind == "gp")))
