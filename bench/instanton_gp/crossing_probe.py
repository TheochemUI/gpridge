#!/usr/bin/env python3
"""GFN2 Hessian at the crossing tau = beta / 4 of a stored orbit, by SCF accuracy.

The Hessian at tau = beta / 4 is compared with the quartic interpolant of
the images at tau = beta / 4 +- d and +- 2 d. A sample that the orbit makes
smooth matches the interpolant to O(d^4); an SCF that stops early does not.
The same test runs at tau = beta / 8 for contrast.

    crossing_probe.py ORBIT.npy [--accuracy default,0.01,3.1668e-4,1e-4] [--offset 1e-3]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "gpr_optim" / "instanton" / "spectral"))

from spectral import cosine_path  # noqa: E402
from gpr_optim.instanton.gfn2 import GFN2  # noqa: E402
from gpr_optim.instanton.solve import TruePotential  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
KB = 3.1668152e-6


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orbit")
    ap.add_argument("--temperature", type=float, default=100.0)
    ap.add_argument("--accuracy", default="default,0.01,3.1668152e-4,1e-4")
    ap.add_argument(
        "--offset", type=float, default=1e-3, help="d as a fraction of beta"
    )
    args = ap.parse_args()
    coeff = np.load(args.orbit)
    symbols = json.loads((DATA / "malo.json").read_text())["symbols"]
    beta = 1.0 / (KB * args.temperature)
    d = args.offset
    for item in args.accuracy.split(","):
        # "default" is tblite's library accuracy, which GFN2 stores as 1.
        accuracy = 1.0 if item == "default" else float(item)
        gfn2 = GFN2(symbols, uhf=0, step=1e-4, accuracy=accuracy)
        bare = TruePotential(gfn2.raw, step=gfn2.step)
        inv = 1.0 / np.sqrt(gfn2.masses)
        row = {"scf_accuracy": accuracy}
        for name, centre in (("beta/4", 0.25), ("beta/8", 0.125)):
            frac = centre + d * np.array([0.0, -2.0, -1.0, 1.0, 2.0])
            x, _ = cosine_path(coeff, beta, frac * beta)
            _, _, h = bare.pes(x, 2)
            w = inv[None, :, None] * h * inv[None, None, :]
            smooth = (-w[1] + 4.0 * w[2] + 4.0 * w[3] - w[4]) / 6.0
            row[name] = {
                "max_abs_W_minus_interpolant": float(np.max(np.abs(w[0] - smooth))),
                "max_abs_W": float(np.max(np.abs(w[0]))),
            }
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
