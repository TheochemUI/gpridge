#!/usr/bin/env python3
"""Malonaldehyde on tblite GFN2, spectral and spectral+GP.

The saddle geometry and the saddle Hessian are the stored arrays. Path
calls are tblite 0.8.0 GFN2. The GP Newton, the K continuation and the
Hill matrix use the analytic posterior Hessian. True calls on that path
are energies and gradients. One central-difference Hessian batch is
evaluated on the unique half of the converged Hill grid and is not a
training update.

The reference 1590.024210880336 is the N=96 bead factor on the xtb
surface; the spectral enclosure on that surface is 726.29898562. Neither
number is a target of the GP-versus-spectral comparison.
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

from cc_galerkin import dealias_M, newton_cc  # noqa: E402
from spectral import CallCounter, _scatter_fold, _unique_fold, fluctuation_samples, imaginary_mode, initial_coefficients  # noqa: E402
from gpr_optim.instanton.gate import Gate  # noqa: E402
from gpr_optim.instanton.gfn2 import GFN2  # noqa: E402
from gpr_optim.instanton.solve import TruePotential, kappa_from_w  # noqa: E402

SADDLE = Path(__file__).resolve().parent / "data"
META = Path(__file__).resolve().parent / "data" / "malo.json"
KB = 3.1668152e-6
REF_N96 = 1590.024210880336
REF_SPECTRAL = 726.29898562


def _finite_kappa(coeff, beta, masses, w, frames, energy, x_ts, e_ts, h_ts):
    kappa, logk, action, raw_term = kappa_from_w(
        coeff, beta, masses, w, frames, energy, x_ts, e_ts, h_ts, n_remove=7
    )
    if not np.isfinite(kappa):
        kappa = None
    return kappa, float(logk), float(action), float(raw_term)


def _mass_weight(hess, masses):
    inv = 1.0 / np.sqrt(masses)
    return inv[None, :, None] * hess * inv[None, None, :]


def main():
    meta = json.loads(META.read_text())
    symbols = meta["symbols"]
    pes = GFN2(symbols, uhf=0, step=1e-4)
    data = SADDLE
    x_ts = np.loadtxt(data / "malo_saddle_x.txt")
    e_ts = float(np.loadtxt(data / "malo_saddle_e.txt"))
    h_ts = np.loadtxt(data / "malo_saddle_h.txt")
    masses = pes.masses
    beta = 1.0 / (KB * 100.0)
    mode, _ = imaginary_mode(h_ts, masses)
    coeff = initial_coefficients(x_ts, mode, masses, beta, 0.6, 8)
    diag = len(sys.argv) > 1 and sys.argv[1] == "diag"
    use_gp = len(sys.argv) > 1 and sys.argv[1] == "gp"
    clock = {"gfn2": 0.0}
    real_raw = pes.raw

    def raw(x, deriv):
        t_call = time.perf_counter()
        out = real_raw(x, deriv)
        clock["gfn2"] += time.perf_counter() - t_call
        return out

    pes.raw = raw
    dummy = CallCounter()
    t0 = time.perf_counter()
    if use_gp:
        k_max = 14
        if len(sys.argv) > 2:
            k_max = max(int(v) for v in sys.argv[2].split(","))
        # The orbit at K has dealias_M(K)+1 Clenshaw-Curtis nodes, and the
        # Hill grid adds nq/2+1 more. Keep enough rows to cover both.
        budget = 96 if k_max <= 14 else 160
        gate = Gate(
            raw, x_ts, e_ts, np.zeros_like(x_ts), h_ts, masses,
            tau=1e-5, tau_h=10.0, hess_step=1e-4, budget=budget,
        )
        driver = gate.pes
    else:
        bare = TruePotential(raw, step=1e-4)
        driver = bare.pes
        gate = None
    if len(sys.argv) > 2:
        ks = [int(v) for v in sys.argv[2].split(",")]
    else:
        ks = [8, 14]
    stages = []
    for i, k in enumerate(ks):
        stages.append((k, 1e-7 if i else 1e-6, 6 if i else 8, 0.15 if i else 0.25))
    history = []
    for k, tol, iters, cap in stages:
        grown = np.zeros((k, coeff.shape[1]))
        grown[: coeff.shape[0]] = coeff
        coeff = grown
        coeff, hist = newton_cc(coeff, beta, masses, driver, dummy, tol, iters, cap, dealias_M(k))
        history.append({"K": k, "residual": hist[-1]["residual"], "iters": hist})
        print("stage", k, hist[-1], file=sys.stderr, flush=True)
    nq = 256
    if use_gp:
        after_newton = gate.as_dict()
        w, frames = fluctuation_samples(coeff, beta, masses, gate.pes, dummy, nq)
        after_hill = gate.as_dict()
        energy = gate.true_energies(frames)
        energy_gp, _, _, _, _ = gate._from_model(frames, 0, variance=False)
        uniq, _, _ = _unique_fold(frames)
        stats, true_h, _ = gate.hessian_check(uniq)
        true_full = _scatter_fold(true_h, nq)
        w_true = _mass_weight(true_full, masses)
        calls = gate.as_dict()
        calls["after_newton"] = after_newton
        calls["after_hill"] = after_hill
        calls["hessian_check"] = stats
        calls["search_hessian"] = 0
    else:
        w, frames = fluctuation_samples(coeff, beta, masses, driver, dummy, nq)
        energy, _, _ = driver(frames, 0)
        energy_gp = None
        w_true = None
        calls = bare.as_dict()
        stats = None
    kappa, logk, action, raw_term = _finite_kappa(
        coeff, beta, masses, w, frames, energy, x_ts, e_ts, h_ts
    )
    kappa_true_orbit = None
    action_gp = None
    raw_true_orbit = None
    if use_gp:
        kappa_true_orbit, _, _, raw_true_orbit = _finite_kappa(
            coeff, beta, masses, w_true, frames, energy, x_ts, e_ts, h_ts
        )
        _, _, action_gp, _ = _finite_kappa(
            coeff, beta, masses, w, frames, energy_gp, x_ts, e_ts, h_ts
        )
    diag_out = None
    if diag:
        # Same orbit as the uncoupled solve. Train on its energies and
        # gradients only, then score the analytic posterior Hessian.
        k_max = max(ks)
        budget = 96 if k_max <= 14 else 160
        held = Gate(
            raw, x_ts, e_ts, np.zeros_like(x_ts), h_ts, masses,
            tau=1e-5, tau_h=10.0, hess_step=1e-4, budget=budget,
        )
        w_gp, frames_gp = fluctuation_samples(coeff, beta, masses, held.pes, dummy, nq)
        uniq, _, _ = _unique_fold(frames_gp)
        stats_d, true_h, _ = held.hessian_check(uniq)
        w_chk = _mass_weight(_scatter_fold(true_h, nq), masses)
        k_gp, log_gp, _, raw_gp = _finite_kappa(
            coeff, beta, masses, w_gp, frames_gp, energy, x_ts, e_ts, h_ts
        )
        k_chk, _, _, raw_chk = _finite_kappa(
            coeff, beta, masses, w_chk, frames_gp, energy, x_ts, e_ts, h_ts
        )
        diag_out = {
            "kappa_gp_on_bare_orbit": k_gp,
            "log_kappa_gp_on_bare_orbit": log_gp,
            "raw_gp_on_bare_orbit": raw_gp,
            "kappa_check_on_bare_orbit": k_chk,
            "raw_check_on_bare_orbit": raw_chk,
            "hessian_check": stats_d,
            "length_scale": held.model.length_scale if held.model._ready else None,
            "observations": held.model.n,
            "calls": held.as_dict(),
        }
    wall = time.perf_counter() - t0
    out = {
        "use_gp": use_gp,
        "K": ks,
        "kappa": kappa,
        "log_kappa": logk,
        "action": action,
        "raw": raw_term,
        "kappa_true_orbit": kappa_true_orbit,
        "raw_true_orbit": raw_true_orbit,
        "action_gp": action_gp,
        "residual": history[-1]["residual"],
        "history": history,
        "hessian_check": stats,
        "calls": calls,
        "wall_seconds": wall,
        "gfn2_seconds": clock["gfn2"],
        "gp_overhead_seconds": wall - clock["gfn2"],
        "rel_n96": None if kappa is None else abs(kappa - REF_N96) / REF_N96,
        "rel_spectral_enclosure": None if kappa is None else abs(kappa - REF_SPECTRAL) / REF_SPECTRAL,
        "references": {"n96": REF_N96, "spectral_enclosure": REF_SPECTRAL},
        "diag": diag_out,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
