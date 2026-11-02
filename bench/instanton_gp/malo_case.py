#!/usr/bin/env python3
"""Malonaldehyde on tblite GFN2, spectral and spectral+GP.

The saddle geometry and the saddle Hessian are the stored arrays. The path
calls are tblite 0.8.0 GFN2. The reference 1590.024210880336 is the N=96
bead factor on the xtb surface; the spectral enclosure on that surface is
726.29898562. Both comparisons are reported. Nothing is adjusted to either.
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

from cc_galerkin import cc_grid, cosine_at, dealias_M, newton_cc  # noqa: E402
from spectral import CallCounter, imaginary_mode, initial_coefficients  # noqa: E402
from gpr_optim.instanton.circle_hess import posterior_mean  # noqa: E402
from gpr_optim.instanton.gate import Gate  # noqa: E402
from gpr_optim.instanton.gfn2 import GFN2  # noqa: E402
from gpr_optim.instanton.solve import TruePotential, kappa_from_w  # noqa: E402
from spectral import cosine_path  # noqa: E402

SADDLE = Path(__file__).resolve().parent / "data"
META = Path(__file__).resolve().parent / "data" / "malo.json"
KB = 3.1668152e-6
REF_N96 = 1590.024210880336
REF_SPECTRAL = 726.29898562


def main():
    meta = json.loads(META.read_text())
    symbols = meta["symbols"]
    pes = GFN2(symbols, uhf=0, step=1e-4)
    data = SADDLE.parent
    x_ts = np.loadtxt(data / "malo_saddle_x.txt")
    e_ts = float(np.loadtxt(data / "malo_saddle_e.txt"))
    h_ts = np.loadtxt(data / "malo_saddle_h.txt")
    masses = pes.masses
    beta = 1.0 / (KB * 100.0)
    mode, _ = imaginary_mode(h_ts, masses)
    coeff = initial_coefficients(x_ts, mode, masses, beta, 0.6, 8)
    use_gp = len(sys.argv) > 1 and sys.argv[1] == "gp"
    raw = pes.raw
    dummy = CallCounter()
    t0 = time.perf_counter()
    if use_gp:
        gate = Gate(raw, x_ts, e_ts, np.zeros_like(x_ts), h_ts, masses, tau=1e-6, tau_h=1e-7, budget=48)
        driver = gate.pes
    else:
        bare = TruePotential(raw, step=1e-4)
        driver = bare.pes
    if len(sys.argv) > 2:
        ks = [int(v) for v in sys.argv[2].split(",")]
    else:
        ks = [8, 14]
    stages = []
    for i, k in enumerate(ks):
        stages.append((k, 1e-7 if i else 1e-6, 6 if i else 8, 0.15 if i else 0.25))
    for k, tol, iters, cap in stages:
        grown = np.zeros((k, coeff.shape[1]))
        grown[: coeff.shape[0]] = coeff
        coeff = grown
        coeff, hist = newton_cc(coeff, beta, masses, driver, dummy, tol, iters, cap, dealias_M(k))
        print("stage", k, hist[-1], flush=True)
    if use_gp:
        polish = TruePotential(raw, step=1e-4)
        coeff, hist = newton_cc(coeff, beta, masses, polish.pes, dummy, 1e-7, 6, 0.15, dealias_M(coeff.shape[0]))
        hess = polish.last_h
        bandwidth = hess.shape[0] - 1
        _, tail = posterior_mean(beta, cc_grid(bandwidth, beta)[0], hess)
        print("polish_tail", tail, "bandwidth", bandwidth, flush=True)
        nq = 256
        tau = np.arange(nq) * beta / nq
        theta = 2.0 * np.pi * tau / beta
        predicted, tail = posterior_mean(beta, theta, hess)
        inv = 1.0 / np.sqrt(masses)
        # The cosine tail is the highest coefficient. When it is still
        # above 1e-8 Hartree/Bohr^2 the Hill grid is filled with true
        # Hessians, which is the same fluctuation operator as the
        # uncoupled solve. The circle mean is kept as a diagnostic.
        from spectral import fluctuation_samples
        if tail > 1e-8:
            w, frames = fluctuation_samples(coeff, beta, masses, polish.pes, dummy, nq)
            circle_w = inv[None, :, None] * predicted * inv[None, None, :]
        else:
            w = inv[None, :, None] * predicted * inv[None, None, :]
            frames = cosine_path(coeff, beta, tau)[0]
            circle_w = w
        energy, _, _ = raw(frames, 0)
        calls = gate.as_dict()
        for key in ("energy", "gradient", "hessian", "displaced_gradients"):
            calls[key] += polish.as_dict()[key]
        calls["energy"] += len(energy)
        calls["gradient_evaluations"] = calls["gradient"] + calls["displaced_gradients"]
    else:
        from spectral import fluctuation_samples
        nq = 256
        w, frames = fluctuation_samples(coeff, beta, masses, driver, dummy, nq)
        energy, _, _ = driver(frames, 0)
        calls = bare.as_dict()
        tail = None
    kappa, logk, action, raw_term = kappa_from_w(
        coeff, beta, masses, w, frames, energy, x_ts, e_ts, h_ts, n_remove=7
    )
    wall = time.perf_counter() - t0
    out = {
        "use_gp": use_gp,
        "kappa": kappa,
        "log_kappa": logk,
        "action": action,
        "raw": raw_term,
        "residual": hist[-1]["residual"],
        "tail": tail,
        "calls": calls,
        "wall_seconds": wall,
        "rel_n96": abs(kappa - REF_N96) / REF_N96,
        "rel_spectral_enclosure": abs(kappa - REF_SPECTRAL) / REF_SPECTRAL,
        "references": {"n96": REF_N96, "spectral_enclosure": REF_SPECTRAL},
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
