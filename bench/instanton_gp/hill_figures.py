#!/usr/bin/env python3
"""Hill figures of a stored malonaldehyde orbit, on GFN2 samples drawn once.

    hill_figures.py samples ORBIT.npy SAMPLES.npz   # 1024 images, derived SCF accuracy
    hill_figures.py sections SAMPLES.npz            # the Hill section of every rung
    hill_figures.py residue SAMPLES.npz             # the smallest mean curvatures
    hill_figures.py ring-polymer SAMPLES.npz        # ring-polymer against Hill determinant
    hill_figures.py determinants SAMPLES.npz --repeats 6 [--no-sections]

``samples`` draws the Hessians of the 1024-image grid at the SCF accuracy that
kappa_tol 1e-6 gives at 100 K, the samples of the default ladder of
hill_grid.py. The other commands take rung N as every (1024 / N)-th saved
image, the images that the nested grid samples on that rung, so they cost
only determinants. ``ring-polymer`` times one finite-difference determinant
per rung and gives its difference from the Hill value as the median and range
over seeded start vectors of eigsh. ``determinants`` times the ladder of
hill_grid.py on the saved samples, with the section ladder or with the section
N // 4, and ends with the median and quartiles of its repeats. Each result is
one JSON line.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, splu

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "python" / "gpr_optim" / "instanton" / "spectral"))

import hill  # noqa: E402
from quadrature import section_ladder, section_start  # noqa: E402
from spectral import CallCounter, FluctuationGrid, hill_ladder  # noqa: E402
from gpr_optim.instanton.gfn2 import GFN2, scf_accuracy  # noqa: E402
from gpr_optim.instanton.solve import TruePotential, kappa_from_w  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"
KB = 3.1668152e-6
KAPPA_TOL = 1e-6
RUNGS = (128, 256, 512, 1024)
ZERO_MODES = 7
START_VECTORS = 8


def _emit(row):
    print(json.dumps(row), flush=True)


def _load(path):
    saved = np.load(path)
    return (
        saved["w"],
        saved["frames"],
        saved["energy"],
        saved["coeff"],
        float(saved["beta"]),
        saved["masses"],
    )


def _scorer(path, memo=False):
    w_all, x_all, e_all, coeff, beta, masses = _load(path)
    x_ts = np.loadtxt(DATA / "malo_saddle_x.txt")
    e_ts = float(np.loadtxt(DATA / "malo_saddle_e.txt"))
    h_ts = np.loadtxt(DATA / "malo_saddle_h.txt")
    n_all = w_all.shape[0]
    values = {}

    def score(nq, modes=None):
        if memo and (nq, modes) in values:
            return {"log_kappa": values[nq, modes]}
        step = n_all // nq
        _, logk, _, _ = kappa_from_w(
            coeff,
            beta,
            masses,
            w_all[::step],
            x_all[::step],
            e_all[::step],
            x_ts,
            e_ts,
            h_ts,
            modes=modes,
        )
        values[nq, modes] = logk
        return {"log_kappa": logk}

    return score, int(coeff.shape[0]), n_all


def samples(args):
    orbit = Path(args.orbit)
    coeff = np.load(orbit)
    beta = 1.0 / (KB * 100.0)
    accuracy = scf_accuracy(KAPPA_TOL, beta)
    meta = json.loads((DATA / "malo.json").read_text())
    gfn2 = GFN2(meta["symbols"], uhf=0, step=1e-4, accuracy=accuracy)
    bare = TruePotential(gfn2.raw, step=gfn2.step)
    grid = FluctuationGrid(coeff, beta, gfn2.masses, bare.pes, CallCounter())
    t0 = time.perf_counter()
    w, frames, energy = grid.samples(RUNGS[-1])
    seconds = time.perf_counter() - t0
    np.savez(
        args.samples,
        w=w,
        frames=frames,
        energy=energy,
        coeff=coeff,
        beta=beta,
        masses=gfn2.masses,
    )
    _emit(
        {
            "orbit_sha256": hashlib.sha256(orbit.read_bytes()).hexdigest(),
            "orbit_shape": list(coeff.shape),
            "tblite": importlib.metadata.version("tblite"),
            "scf_accuracy": accuracy,
            "fluctuation_samples": RUNGS[-1],
            "images": grid.images,
            "hessians": bare.as_dict()["hessian"],
            "seconds": seconds,
        }
    )


def sections(args):
    score, cosines, n_all = _scorer(args.samples, memo=True)
    scored = {}

    def recorded(nq, modes=None):
        scored.setdefault(nq, []).append(modes)
        return score(nq, modes)

    ladder = hill_ladder(
        recorded, cosines, KAPPA_TOL, max_fluctuation_samples=n_all, sections=True
    )
    for nq in sorted(scored):
        section = section_ladder(
            lambda m, nq=nq: score(nq, m),
            section_start(cosines),
            nq // 4,
            0.5 * KAPPA_TOL,
        )
        _emit(
            {
                "fluctuation_samples": nq,
                "sections_scored": scored[nq],
                "modes": section["modes"],
                "error_estimate": section["error_estimate"],
                "converged": section["converged"],
                "log_kappa": section["log_kappa"],
            }
        )
    _emit(
        {
            "log_kappa": ladder["log_kappa"],
            "fluctuation_samples": ladder["fluctuation_samples"],
            "hill_modes": ladder["hill_modes"],
            "section_error": ladder["section_error"],
            "stopped": ladder["stopped"],
        }
    )


def residue(args):
    w_all, _, _, _, beta, _ = _load(args.samples)
    n_all = w_all.shape[0]
    modes = 32
    for nq in RUNGS:
        w_hat = np.fft.fft(w_all[:: n_all // nq], axis=0) / nq
        mean = 0.5 * (w_hat[0].real + w_hat[0].real.T)
        omega, rot = np.linalg.eigh(mean)
        zero = math.sqrt(np.finfo(np.float64).eps) * float(np.max(np.abs(omega)))
        zeroed = np.where(np.abs(omega) <= zero, 0.0, omega)
        as_is = hill.coupling_logdet_tail(w_hat, omega, rot, beta, modes)
        fixed = hill.coupling_logdet_tail(w_hat, zeroed, rot, beta, modes)
        _emit(
            {
                "fluctuation_samples": nq,
                "smallest_abs_mean_curvatures": [
                    float(v) for v in np.sort(np.abs(omega))[:6]
                ],
                "zero_line": zero,
                "modes": modes,
                "coupling_tail": as_is,
                "coupling_tail_zeroed": fixed,
                "log_kappa_gain_when_zeroed": 0.5 * (as_is - fixed),
            }
        )


def ring_polymer(args):
    w_all, _, _, _, beta, _ = _load(args.samples)
    n_all, d, _ = w_all.shape
    for nq in RUNGS:
        w = w_all[:: n_all // nq]
        h = beta / nq
        t0 = time.perf_counter()
        ring = sp.diags(
            [np.full(nq, 2.0), np.full(nq - 1, -1.0), np.full(nq - 1, -1.0)],
            [0, 1, -1],
            format="lil",
        )
        ring[0, nq - 1] = ring[nq - 1, 0] = -1.0
        blocks = sp.bsr_matrix(
            (w, np.arange(nq), np.arange(nq + 1)), shape=(nq * d, nq * d)
        )
        a = (sp.kron(ring.tocsc(), sp.identity(d)) / h**2 + blocks).tocsc()
        logdet = float(np.sum(np.log(np.abs(splu(a).U.diagonal()))))
        k = np.arange(1, nq)
        free = d * float(np.sum(np.log(4.0 * np.sin(np.pi * k / nq) ** 2 / h**2)))
        # The smallest eigenvalues include translations at the rounding level, which
        # eigsh resolves only to a few 1e-6 in their logarithm, depending on its start
        # vector; seeded start vectors make the spread and its median repeat.
        log_ratios = []
        for seed in range(START_VECTORS):
            small = eigsh(
                a,
                k=ZERO_MODES,
                sigma=0.0,
                which="LM",
                v0=np.random.default_rng(seed).standard_normal(nq * d),
                return_eigenvectors=False,
            )
            log_ratios.append(logdet - float(np.sum(np.log(np.abs(small)))) - free)
            if seed == 0:
                seconds = time.perf_counter() - t0
        exact = hill.hill_log_ratio(w, beta, ZERO_MODES)["log_ratio"]
        differences = -0.5 * (np.asarray(log_ratios) - exact)
        _emit(
            {
                "fluctuation_samples": nq,
                "log_ratio_ring_polymer": float(np.median(log_ratios)),
                "log_ratio_hill": exact,
                "ln_kappa_difference": float(np.median(differences)),
                "ln_kappa_difference_range": [
                    float(differences.min()),
                    float(differences.max()),
                ],
                "start_vectors": START_VECTORS,
                "ring_polymer_seconds": seconds,
            }
        )


def determinants(args):
    score, cosines, n_all = _scorer(args.samples)
    seconds = []
    for run in range(1, args.repeats + 1):
        t0 = time.perf_counter()
        ladder = hill_ladder(
            score,
            cosines,
            KAPPA_TOL,
            max_fluctuation_samples=n_all,
            sections=args.sections,
        )
        seconds.append(time.perf_counter() - t0)
        _emit(
            {
                "run": run,
                "sections": args.sections,
                "log_kappa": ladder["log_kappa"],
                "error_estimate": ladder["error_estimate"],
                "hill_modes": ladder.get("hill_modes"),
                "fluctuation_samples": ladder["fluctuation_samples"],
                "determinant_seconds": seconds[-1],
            }
        )
    q1, median, q3 = np.percentile(seconds, [25, 50, 75])
    _emit(
        {
            "sections": args.sections,
            "runs": len(seconds),
            "determinant_seconds": {"median": median, "q1": q1, "q3": q3},
        }
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    one = sub.add_parser("samples")
    one.add_argument("orbit")
    one.add_argument("samples")
    one.set_defaults(run=samples)
    for name, run in (
        ("sections", sections),
        ("residue", residue),
        ("ring-polymer", ring_polymer),
    ):
        one = sub.add_parser(name)
        one.add_argument("samples")
        one.set_defaults(run=run)
    one = sub.add_parser("determinants")
    one.add_argument("samples")
    one.add_argument("--repeats", type=int, default=6)
    one.add_argument(
        "--sections",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="the section ladder (default) or, with --no-sections, N // 4",
    )
    one.set_defaults(run=determinants)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
