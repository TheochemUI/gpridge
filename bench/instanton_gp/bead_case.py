#!/usr/bin/env python3
"""Half-ring bead instanton, bare and behind the same GP gate.

This is the bead workflow used for the CBE comparison. sige_repro was not
fetchable from this environment (the GitHub repository returned 404), so
the measurement is this half-ring Newton, which is the bead instanton that
workflow runs on CBE.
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
sys.path.insert(0, str(ROOT / "python" / "gpr_optim" / "instanton" / "bead"))
sys.path.insert(0, str(ROOT / "python" / "gpr_optim" / "instanton" / "spectral"))

from gpr_optim.instanton.bead.continuation import Solver  # noqa: E402
from gpr_optim.instanton.cbe import MASSES, REFERENCE, analytic_hessian, load  # noqa: E402
from gpr_optim.instanton.gate import Gate  # noqa: E402
from gpr_optim.instanton.solve import TruePotential  # noqa: E402
from gpr_optim.instanton.bead.ring import saddle_spectrum  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
LIB = Path(__file__).resolve().parent / "libcbe.so"


class Adapter:
    def __init__(self, pes, owner):
        self.pes_fn = pes
        self.owner = owner
        self.mass = MASSES
        self.dim = MASSES.size

    def eval(self, u, hessian=False):
        return self.pes_fn(u, 2 if hessian else 1)

    def snapshot(self):
        return self.owner.as_dict()


def saddle_dict(raw):
    x = np.loadtxt(DATA / "cbe_saddle_x.txt")
    energy = float(np.loadtxt(DATA / "cbe_saddle_e.txt"))
    hess = analytic_hessian(raw, x)[0]
    vib, log_i, rank = saddle_spectrum(x, hess, MASSES)
    hw = hess / np.sqrt(np.outer(MASSES, MASSES))
    _w, vec = np.linalg.eigh(0.5 * (hw + hw.T))
    mode = vec[:, 0] / np.sqrt(MASSES)
    return {
        "x": x,
        "energy": energy,
        "hess": hess,
        "gradient": 0.0,
        "vib": vib,
        "log_i": log_i,
        "rank": rank,
        "omega": float(np.sqrt(-vib[0])),
        "n_imag": int(np.sum(vib < -1e-8)),
        "mode_cart": mode,
        "expect_rank": 6,
    }


def run(temperature, use_gp, tol_log=1e-3, max_n=128):
    from gpr_optim.instanton.bead.continuation import run_temperature_curve

    raw = load(LIB)
    sad = saddle_dict(raw)
    if use_gp:
        gate = Gate(
            raw,
            sad["x"],
            sad["energy"],
            np.zeros(MASSES.size),
            sad["hess"],
            MASSES,
            # Continuation sees the posterior Hessian. True calls are energies
            # and gradients. tau_h is unused.
            tau=1e-5,
            tau_h=1e-6,
            budget=48,
        )
        owner = gate
        search = Adapter(gate.pes, gate)
    else:
        true = TruePotential(raw)
        owner = true
        search = Adapter(true.pes, true)
    solver = Solver(search, MASSES, sad, expect_rank=6, cap=0.12)
    t0 = time.perf_counter()
    curve = run_temperature_curve(
        solver,
        sad["omega"],
        sad["mode_cart"],
        [float(temperature)],
        tol_log=tol_log,
        max_n=max_n,
        calibrate=True,
        log=lambda *_a, **_k: None,
    )
    polish_calls = None
    point = curve["points"][0]
    if use_gp and "final_u" in curve:
        # The continuation may have followed the surrogate. One true-surface
        # Newton from that ring is the number that is compared with the bead column.
        polish = TruePotential(raw)
        solver.pes = Adapter(polish.pes, polish)
        beta = 1.0 / (3.1668152e-6 * float(temperature))
        info = solver.fixed_beta(curve["final_u"], beta, max_iter=10)
        if info["converged"]:
            point = solver.certify(info)
            point["certificate"] = point["certificate"]
        polish_calls = polish.as_dict()
    wall = time.perf_counter() - t0
    kappa = point.get("kappa")
    ref = REFERENCE[float(temperature)]
    rel = None if kappa is None else abs(kappa - ref) / abs(ref)
    calls = owner.as_dict()
    if polish_calls is not None:
        for key in ("energy", "gradient", "hessian", "displaced_gradients"):
            calls[key] = calls.get(key, 0) + polish_calls[key]
        calls["gradient_evaluations"] = calls["gradient"] + calls["displaced_gradients"]
        calls["polish"] = polish_calls
    return {
        "temperature": temperature,
        "use_gp": use_gp,
        "N": point.get("N"),
        "converged": bool(point["certificate"]["native_rate_computed"]),
        "kappa": kappa,
        "relative_error": rel,
        "gradient": point.get("gradient"),
        "calls": calls,
        "wall_seconds": wall,
        "reference": ref,
    }


if __name__ == "__main__":
    temperature = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0
    kind = sys.argv[2] if len(sys.argv) > 2 else "bare"
    print(json.dumps(run(temperature, kind == "gp"), indent=2, default=str))
