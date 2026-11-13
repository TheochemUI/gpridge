#!/usr/bin/env python3
"""ln kappa of a stored malonaldehyde orbit on tblite GFN2, by Hill image count.

The orbit is a (K, 27) array of cosine coefficients at 100 K. The saddle is
the stored saddle of data/. Hessians are central differences of the GFN2
gradient with the 1e-4 Bohr step of malo_case.py, through TruePotential.

    hill_grid.py ORBIT.npy                      # Richardson ladder, derived SCF accuracy
    hill_grid.py ORBIT.npy --fluctuation-samples 256 --scf-accuracy default
    hill_grid.py ORBIT.npy --doubling 256,512,1024 --scf-accuracy default

The first form is the default of solve_cbe. The second is the fixed count
before the ladder. The third prints the plain doubling sequence of one
orbit, one JSON line per image count. Each run prints one JSON line.
"""

from __future__ import annotations

import argparse
import hashlib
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

from spectral import CallCounter, FluctuationGrid, _ladder_record, hill_ladder  # noqa: E402
from gpr_optim.instanton.gfn2 import GFN2, scf_accuracy  # noqa: E402
from gpr_optim.instanton.solve import TruePotential, kappa_from_w  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
KB = 3.1668152e-6


def _accuracy(arg, kappa_tol, beta):
    if arg == "default":
        # tblite's library default, which GFN2 sets explicitly.
        return 1.0
    if arg == "derived":
        return scf_accuracy(kappa_tol, beta)
    return float(arg)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orbit")
    ap.add_argument("--temperature", type=float, default=100.0)
    ap.add_argument("--kappa-tol", type=float, default=1e-6)
    ap.add_argument("--fluctuation-samples", type=int, default=None)
    ap.add_argument("--max-fluctuation-samples", type=int, default=None)
    ap.add_argument(
        "--scf-accuracy",
        default="derived",
        help="'derived' (from --kappa-tol), 'default' (tblite), or a number",
    )
    ap.add_argument(
        "--doubling",
        default=None,
        help="comma-separated image counts; print ln kappa at each, no ladder",
    )
    args = ap.parse_args()

    orbit = Path(args.orbit)
    coeff = np.load(orbit)
    meta = json.loads((DATA / "malo.json").read_text())
    x_ts = np.loadtxt(DATA / "malo_saddle_x.txt")
    e_ts = float(np.loadtxt(DATA / "malo_saddle_e.txt"))
    h_ts = np.loadtxt(DATA / "malo_saddle_h.txt")
    beta = 1.0 / (KB * args.temperature)
    accuracy = _accuracy(args.scf_accuracy, args.kappa_tol, beta)
    gfn2 = GFN2(meta["symbols"], uhf=0, step=1e-4, accuracy=accuracy)
    masses = gfn2.masses
    clock = {"gfn2": 0.0, "kappa": 0.0}

    def raw(x, deriv):
        t_call = time.perf_counter()
        out = gfn2.raw(x, deriv)
        clock["gfn2"] += time.perf_counter() - t_call
        return out

    bare = TruePotential(raw, step=gfn2.step)
    grid = FluctuationGrid(coeff, beta, masses, bare.pes, CallCounter())

    def score(nq, modes=None):
        w, frames, energy = grid.samples(nq)
        t_kappa = time.perf_counter()
        kappa, logk, action, raw_term = kappa_from_w(
            coeff, beta, masses, w, frames, energy, x_ts, e_ts, h_ts, modes=modes
        )
        clock["kappa"] += time.perf_counter() - t_kappa
        return {"log_kappa": logk, "action": action, "raw": raw_term}

    head = {
        "orbit_sha256": hashlib.sha256(orbit.read_bytes()).hexdigest(),
        "cosines": int(coeff.shape[0]),
        "temperature_K": args.temperature,
        "kappa_tol": args.kappa_tol,
        "scf_accuracy": accuracy,
    }
    t0 = time.perf_counter()
    if args.doubling is not None:
        for nq in (int(v) for v in args.doubling.split(",")):
            t_n = time.perf_counter()
            row = score(nq)
            print(
                json.dumps(
                    {
                        **head,
                        "fluctuation_samples": nq,
                        **row,
                        "seconds": time.perf_counter() - t_n,
                        "hessians": bare.hessian,
                    }
                ),
                flush=True,
            )
        return
    ladder = hill_ladder(
        score,
        coeff.shape[0],
        args.kappa_tol,
        args.fluctuation_samples,
        args.max_fluctuation_samples,
        sections=True,
    )
    wall = time.perf_counter() - t0
    calls = bare.as_dict()
    print(
        json.dumps(
            {
                **head,
                "mode": "fixed" if args.fluctuation_samples is not None else "ladder",
                "log_kappa": ladder["log_kappa"],
                "error_estimate": ladder["error_estimate"],
                "fluctuation_samples": ladder["fluctuation_samples"],
                "converged": ladder["converged"],
                "stopped": ladder["stopped"],
                "order": ladder["order"],
                "hill_modes": ladder.get("hill_modes"),
                "wall_seconds": wall,
                "gfn2_seconds": clock["gfn2"],
                "kappa_seconds": clock["kappa"],
                "hessians": calls["hessian"],
                "gradient_evaluations": calls["gradient_evaluations"],
                "ladder": _ladder_record(ladder),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
