#!/usr/bin/env python3
"""Malonaldehyde on tblite GFN2, spectral and spectral+GP.

The saddle geometry and the saddle Hessian are the stored arrays. Path
calls are tblite 0.8.0 GFN2. The coupled search minimises the true action
with its gradient. One true-Hessian Newton step polishes the last stage
when that residual is still above the uncoupled tolerance, and the Hill
matrix uses the true Hessian.

    malo_case.py [bare|gp|diag] [K,K,...] [--kappa-tol T]
                 [--fluctuation-samples N] [--scf-accuracy derived|default|A]

The Hill image count comes from the Richardson ladder of spectral.hill_ladder
for the relative tolerance --kappa-tol on kappa, and the tblite SCF accuracy
from the same tolerance (gfn2.scf_accuracy). --fluctuation-samples 256
--scf-accuracy default is the run before the ladder.

The reference 1590.024210880336 is the N=96 bead factor on the xtb
surface; the spectral enclosure on that surface is 726.29898562. Neither
number is a target of the GP-versus-spectral comparison.
"""

from __future__ import annotations

import argparse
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

from gpr_optim.instanton.spectral.cc_galerkin import dealias_M, newton_cc  # noqa: E402
from gpr_optim.instanton.spectral.spectral import (  # noqa: E402
    CallCounter,
    FluctuationGrid,
    _ladder_record,
    _scatter_fold,
    _unique_fold,
    fluctuation_samples,
    hill_ladder,
    imaginary_mode,
    initial_coefficients,
)
from gpr_optim.instanton.action_opt import minimize_action, polish_hessian  # noqa: E402
from gpr_optim.instanton.gate import Gate  # noqa: E402
from gpr_optim.instanton.gfn2 import GFN2, scf_accuracy  # noqa: E402
from gpr_optim.instanton.solve import TruePotential, kappa_from_w  # noqa: E402

SADDLE = Path(__file__).resolve().parent / "data"
META = Path(__file__).resolve().parent / "data" / "malo.json"
KB = 3.1668152e-6
REF_N96 = 1590.024210880336
REF_SPECTRAL = 726.29898562


def _finite_kappa(coeff, beta, masses, w, frames, energy, x_ts, e_ts, h_ts, modes=None):
    kappa, logk, action, raw_term = kappa_from_w(
        coeff,
        beta,
        masses,
        w,
        frames,
        energy,
        x_ts,
        e_ts,
        h_ts,
        n_remove=7,
        modes=modes,
    )
    if not np.isfinite(kappa):
        kappa = None
    return kappa, float(logk), float(action), float(raw_term)


def _mass_weight(hess, masses):
    inv = 1.0 / np.sqrt(masses)
    return inv[None, :, None] * hess * inv[None, None, :]


def _scf_accuracy(arg, kappa_tol, beta):
    """tblite accuracy.

    ``default`` is the library value 1. ``derived`` follows kappa_tol.
    """
    if arg == "default":
        return 1.0
    if arg == "derived":
        return scf_accuracy(kappa_tol, beta)
    return float(arg)


def _args():
    ap = argparse.ArgumentParser(
        description="Malonaldehyde on tblite GFN2, spectral and spectral+GP."
    )
    ap.add_argument("mode", nargs="?", default="bare")
    ap.add_argument("ks", nargs="?", default=None)
    ap.add_argument("--kappa-tol", type=float, default=1e-6)
    ap.add_argument("--fluctuation-samples", type=int, default=None)
    ap.add_argument("--max-fluctuation-samples", type=int, default=None)
    ap.add_argument("--scf-accuracy", default="derived")
    return ap.parse_args()


def _hill_ladder(
    coeff,
    beta,
    masses,
    pes,
    counter,
    x_ts,
    e_ts,
    h_ts,
    kappa_tol,
    fluctuation_samples,
    max_fluctuation_samples,
):
    """Score ln kappa on nested Hill grids and keep the samples of the finest rung."""
    grid = FluctuationGrid(coeff, beta, masses, pes, counter)

    def score(n, modes):
        w_n, frames_n, energy_n = grid.samples(n)
        kappa_n, logk_n, action_n, raw_n = _finite_kappa(
            coeff, beta, masses, w_n, frames_n, energy_n, x_ts, e_ts, h_ts, modes=modes
        )
        return {"kappa": kappa_n, "log_kappa": logk_n, "action": action_n, "raw": raw_n}

    ladder = hill_ladder(
        score,
        coeff.shape[0],
        kappa_tol,
        fluctuation_samples,
        max_fluctuation_samples,
        stamp=grid.stamp,
        sections=True,
    )
    nq = ladder["fluctuation_samples"]
    w, frames, energy = grid.samples(nq)
    logk = float(ladder["log_kappa"])
    kappa = float(np.exp(logk)) if np.isfinite(logk) else None
    return (
        ladder,
        nq,
        w,
        frames,
        energy,
        kappa,
        logk,
        ladder["result"]["action"],
        ladder["result"]["raw"],
    )


def _gp_solve(
    raw,
    pes,
    x_ts,
    e_ts,
    h_ts,
    masses,
    beta,
    coeff,
    ks,
    clock,
    t0,
    kappa_tol=1e-6,
    fluctuation_samples=None,
    max_fluctuation_samples=None,
    accuracy=1.0,
):
    """Gradient search, one Hessian polish if needed, true Hill grid."""
    stages = []
    for i, k in enumerate(ks):
        tol = 1e-7 if i else 1e-6
        grown = np.zeros((k, coeff.shape[1]))
        grown[: coeff.shape[0]] = coeff
        info = minimize_action(
            raw, grown, beta, masses, e_ts, tol, maxiter=80 if k <= 14 else 30
        )
        coeff = info["coeff"]
        polish = None
        # Intermediate K only has to stay on the instanton. The true Hessian
        # is spent once, on the last stage, if the gradient search is not
        # already inside the tolerance.
        if i == len(ks) - 1 and info["true_residual"] > tol:
            coeff, polish, _hist = polish_hessian(
                raw, coeff, beta, masses, 1e-4, 0.15 if i else 0.25
            )
        stages.append(
            {
                "K": k,
                "iterations": info["iterations"],
                "gradient": info["gradient"],
                "gradient_batches": info["gradient_batches"],
                "true_residual_before_polish": info["true_residual"],
                "b_int": info["b_int"],
                "action_search": info["action"],
                "message": info["message"],
                "polish": polish,
                "history": info["history"],
            }
        )
        print(
            "stage",
            k,
            info["true_residual"],
            "b",
            info["b_int"],
            file=sys.stderr,
            flush=True,
        )
    bare = TruePotential(raw, step=1e-4)
    (
        ladder,
        nq,
        w,
        frames,
        energy,
        kappa,
        logk,
        action,
        raw_term,
    ) = _hill_ladder(
        coeff,
        beta,
        masses,
        bare.pes,
        CallCounter(),
        x_ts,
        e_ts,
        h_ts,
        kappa_tol,
        fluctuation_samples,
        max_fluctuation_samples,
    )
    # Train the GP on gradients the search already evaluated is not free to
    # replay. One new gradient batch at the final beads records the model
    # that the Hessian options are judged against.
    gate = Gate(
        raw,
        x_ts,
        e_ts,
        np.zeros_like(x_ts),
        h_ts,
        masses,
        tau=1e-5,
        hess_step=1e-4,
        budget=256,
    )
    uniq, _, _ = _unique_fold(frames)
    gate.observe_true(uniq)
    search_grad = sum(s["gradient"] for s in stages)
    polish_grad = sum((s["polish"]["gradient"] if s["polish"] else 0) for s in stages)
    polish_disp = sum(
        (s["polish"]["displaced_gradients"] if s["polish"] else 0) for s in stages
    )
    polish_hess = sum((s["polish"]["hessian"] if s["polish"] else 0) for s in stages)
    calls = {
        "energy": search_grad + polish_grad + bare.energy + gate.energy,
        "gradient": search_grad + polish_grad + bare.gradient + gate.gradient,
        "hessian": bare.hessian + polish_hess,
        "displaced_gradients": bare.displaced_gradients + polish_disp,
        "search_gradient": search_grad,
        "polish_hessian": polish_hess,
        "hill_hessian": bare.hessian,
    }
    calls["gradient_evaluations"] = calls["gradient"] + calls["displaced_gradients"]
    calls["observations"] = gate.model.n
    calls["length_scale"] = gate.model.length_scale if gate.model._ready else None
    options = None
    if os.environ.get("INSTANTON_HESS_OPTIONS") == "1":
        options = _hess_options(
            coeff, beta, masses, h_ts, w, frames, energy, x_ts, e_ts, raw_term
        )
    wall = time.perf_counter() - t0
    return {
        "use_gp": True,
        "K": ks,
        "kappa": kappa,
        "log_kappa": logk,
        "action": action,
        "raw": raw_term,
        "residual": stages[-1]["true_residual_before_polish"],
        "stages": stages,
        "calls": calls,
        "kappa_tol": kappa_tol,
        "scf_accuracy": accuracy,
        "fluctuation_samples": nq,
        "fluctuation_error": ladder["error_estimate"],
        "hill_modes": ladder.get("hill_modes"),
        "fluctuation": _ladder_record(ladder),
        "wall_seconds": wall,
        "gfn2_seconds": clock["gfn2"],
        "gp_overhead_seconds": wall - clock["gfn2"],
        "references": {"n96": REF_N96, "spectral_enclosure": REF_SPECTRAL},
        "hess_options": options,
    }


def _hess_options(
    coeff, beta, masses, h_ref, w_true, frames, energy, x_ts, e_ts, raw_true
):
    """Score curvature models against the true Hill raw already in hand.

    Directional curvatures are v^T H_true v, i.e. what an exact
    Hessian-vector product would return. The cost column is the number of
    displaced gradients that product takes (two per direction per bead).
    """

    n_unique = frames.shape[0] // 2 + 1
    h_true = _scatter_fold(
        np.array(
            [
                # w_true is mass-weighted. Recover Cartesian H = S W S.
                np.diag(np.sqrt(masses)) @ w_true[i] @ np.diag(np.sqrt(masses))
                for i in range(n_unique)
            ]
        ),
        frames.shape[0],
    )
    # The fold stored in w_true is the full grid. h_true above used only the
    # first n_unique rows and scattered them again, which matches _scatter_fold
    # if those rows are the unique half. fluctuation_samples builds w that way.
    ref = np.array(h_ref, dtype=np.float64)
    evals, vecs = np.linalg.eigh(0.5 * (ref + ref.T))
    order = np.argsort(evals)

    def raw_of(h_cart):
        inv = 1.0 / np.sqrt(masses)
        ww = inv[None, :, None] * h_cart * inv[None, None, :]
        return _finite_kappa(coeff, beta, masses, ww, frames, energy, x_ts, e_ts, ref)[
            3
        ]

    def low_rank(k):
        use = order[:k]
        acc = np.broadcast_to(ref, h_true.shape).copy()
        v = vecs[:, use]
        lam_ref = evals[use]
        hv = np.einsum("ia,qij,jb->qab", v, h_true, v)
        lam = np.diagonal(hv, axis1=1, axis2=2)
        delta = lam - lam_ref[None, :]
        acc += np.einsum("qa,ia,ja->qij", delta, v, v)
        return acc

    out = []
    # Reference Hessian alone, transported unchanged.
    out.append(
        {
            "name": "saddle_hessian",
            "k": 0,
            "displaced_gradients": 0,
            "raw": raw_of(np.broadcast_to(ref, h_true.shape).copy()),
            "raw_true": raw_true,
        }
    )
    for k in (3, 7, 14):
        h_model = low_rank(k)
        n_beads = n_unique
        out.append(
            {
                "name": "hvp_along_saddle_modes",
                "k": k,
                "displaced_gradients": int(2 * k * n_beads),
                "raw": raw_of(h_model),
                "raw_true": raw_true,
            }
        )
    # (d) Replace the beads whose Hessian differs most from the reference
    # until the raw error drops below 1e-6. Oracle order, using H_true.
    diff = np.array(
        [
            np.linalg.norm(h_true[i] - ref) / max(np.linalg.norm(h_true[i]), 1e-30)
            for i in range(n_unique)
        ]
    )
    rank = np.argsort(diff)[::-1]
    h_work = np.broadcast_to(ref, h_true.shape).copy()
    spent = []
    for n_rep in (1, 4, 8, 16, 32, 64, n_unique):
        h_work = np.broadcast_to(ref, h_true.shape).copy()
        take = rank[:n_rep]
        for i in list(take) + list(frames.shape[0] - np.array(take)):
            if 0 <= int(i) < frames.shape[0]:
                h_work[int(i)] = h_true[int(i)]
        # endpoints are shared; the scatter above double-writes mirrors if i is in the unique half.
        h_work[:n_unique] = ref
        h_work[rank[:n_rep]] = h_true[rank[:n_rep]]
        h_work = _scatter_fold(h_work[:n_unique], frames.shape[0])
        spent.append(
            {
                "name": "replace_worst_beads",
                "beads": int(n_rep),
                "hessian": int(n_rep),
                "raw": raw_of(h_work),
                "raw_true": raw_true,
            }
        )
    for row in out + spent:
        row["raw_error"] = float(row["raw"] - raw_true)
        row["abs_raw_error"] = abs(row["raw_error"])
    return {
        "directional": out,
        "acquisition": spent,
        "frobenius_median": float(np.median(diff)),
        "frobenius_max": float(np.max(diff)),
    }


def main():
    args = _args()
    meta = json.loads(META.read_text())
    symbols = meta["symbols"]
    beta = 1.0 / (KB * 100.0)
    accuracy = _scf_accuracy(args.scf_accuracy, args.kappa_tol, beta)
    pes = GFN2(symbols, uhf=0, step=1e-4, accuracy=accuracy)
    data = SADDLE
    x_ts = np.loadtxt(data / "malo_saddle_x.txt")
    e_ts = float(np.loadtxt(data / "malo_saddle_e.txt"))
    h_ts = np.loadtxt(data / "malo_saddle_h.txt")
    masses = pes.masses
    mode, _ = imaginary_mode(h_ts, masses)
    coeff = initial_coefficients(x_ts, mode, masses, beta, 0.6, 8)
    diag = args.mode == "diag"
    use_gp = args.mode == "gp"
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
    if args.ks is not None:
        ks = [int(v) for v in args.ks.split(",")]
    else:
        ks = [8, 14]
    if use_gp:
        out = _gp_solve(
            raw,
            pes,
            x_ts,
            e_ts,
            h_ts,
            masses,
            beta,
            coeff,
            ks,
            clock,
            t0,
            kappa_tol=args.kappa_tol,
            fluctuation_samples=args.fluctuation_samples,
            max_fluctuation_samples=args.max_fluctuation_samples,
            accuracy=accuracy,
        )
        print(json.dumps(out))
        return
    bare = TruePotential(raw, step=1e-4)
    driver = bare.pes
    stages = []
    for i, k in enumerate(ks):
        stages.append((k, 1e-7 if i else 1e-6, 6 if i else 8, 0.15 if i else 0.25))
    history = []
    for k, tol, iters, cap in stages:
        grown = np.zeros((k, coeff.shape[1]))
        grown[: coeff.shape[0]] = coeff
        coeff = grown
        coeff, hist = newton_cc(
            coeff, beta, masses, driver, dummy, tol, iters, cap, dealias_M(k)
        )
        history.append({"K": k, "residual": hist[-1]["residual"], "iters": hist})
        print("stage", k, hist[-1], file=sys.stderr, flush=True)
    (
        ladder,
        nq,
        w,
        frames,
        energy,
        kappa,
        logk,
        action,
        raw_term,
    ) = _hill_ladder(
        coeff,
        beta,
        masses,
        driver,
        dummy,
        x_ts,
        e_ts,
        h_ts,
        args.kappa_tol,
        args.fluctuation_samples,
        args.max_fluctuation_samples,
    )
    energy_gp = None
    w_true = None
    calls = bare.as_dict()
    stats = None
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
            raw,
            x_ts,
            e_ts,
            np.zeros_like(x_ts),
            h_ts,
            masses,
            tau=1e-5,
            tau_h=10.0,
            hess_step=1e-4,
            budget=budget,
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
        "kappa_tol": args.kappa_tol,
        "scf_accuracy": accuracy,
        "fluctuation_samples": nq,
        "fluctuation_error": ladder["error_estimate"],
        "hill_modes": ladder.get("hill_modes"),
        "fluctuation": _ladder_record(ladder),
        "wall_seconds": wall,
        "gfn2_seconds": clock["gfn2"],
        "gp_overhead_seconds": wall - clock["gfn2"],
        "rel_n96": None if kappa is None else abs(kappa - REF_N96) / REF_N96,
        "rel_spectral_enclosure": None
        if kappa is None
        else abs(kappa - REF_SPECTRAL) / REF_SPECTRAL,
        "references": {"n96": REF_N96, "spectral_enclosure": REF_SPECTRAL},
        "diag": diag_out,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
