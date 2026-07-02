#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Diagnose Baker-16 GP-OIE trajectory failure modes (geometry/force/hyper).

Inputs are the logged per-outer scalars from iso16_B1 (converged 0.293 eV,
oracle=77) and layer16_A (wrong 0.990 eV). We do not need full geometries to
see the structural failure: the climbing index wanders, kappa oscillates
through orders of magnitude, and OCI bursts spend more oracle calls than the
NEB loop -- so the *algorithm* is not SOTA-fast even when the final basin is
right.

Literature anchors used below (not invented):
- Koistinen et al. JCTC 2019 (inverse-distance GP-NEB, variance-driven OIE,
  early stopping / trust on variance).
- Marchildon & Zingg arXiv:2307.05855 (gradient-enhanced cond; principled nugget
  eta ~ n(d+1)/(kappa_max-1)).
- Karvonen & Oates JMLR 2023 (NLML ill-posed for noiseless stationary kernels;
  LOO / priors needed -- we use LOO objective).
- Marks & Gomes JCTC 2025 icFSM-RIC: ~73 gradient calls @ 100% on Baker-24
  is the SOTA bar; 77 calls is *near* budget but 43 of them are failed dimer
  bursts -- that is the efficiency bug.

Run: uv run /tmp/diagnose_baker16_trajectory.py
"""

from __future__ import annotations

import sympy as sp


def main() -> None:
    # --- iso16_B1 outer table (from run.log) ---
    # (outer, bar, kappa, max_gp_F, ci_gp_F, max_var, hi, exit)
    rows = [
        (0, 6.239, 0.0, 37.56, 0.0038, 169.3, 3, "unc_halt"),
        (1, 5.520, 591.9, 9.76, 1.78, 1.13, 5, "converged"),
        (2, 4.226, 255.3, 7.05, 1.87, 0.270, 5, "converged"),
        (3, 3.034, 48.45, 5.15, 0.0027, 0.148, 5, "converged"),
        (4, 2.367, 3.74, 5.45, 0.266, 0.238, 5, "itercap"),
        (5, 1.636, 0.51, 2.82, 0.032, 0.152, 3, "itercap"),
        (6, 5.215, 0.0, 12.04, 16.83, 3.37, 6, "drift"),
        (7, 1.698, 2.39, 5.06, 0.351, 0.145, 3, "itercap"),
        (8, 1.464, 0.0, 1.78, 0.0046, 0.055, 3, "itercap"),
        (9, 1.451, 0.0, 9.59, 2.81, 0.389, 2, "drift"),
        (10, 1.650, 0.0, 13.83, 28.91, 0.409, 8, "drift"),
    ]
    # final: bar=0.293, oracle neb=34 dimer=43, 13 hyper refits

    bars = [r[1] for r in rows]
    kappas = [r[2] for r in rows]
    hi = [r[6] for r in rows]
    F = [r[3] for r in rows]

    # 1) Barrier is NOT monotone -- multi-saddle / path collapse signature
    nonmono = sum(1 for i in range(1, len(bars)) if bars[i] > bars[i - 1] + 0.05)
    print(f"barrier_upcrossings: {nonmono}  (expect 0 on a single-saddle descent)")

    # 2) CI index wanders -- not locked to a reaction coordinate
    hi_span = max(hi) - min(hi)
    print(f"ci_index_span: {hi_span}  (images 2..8; expect span<=1 once CI active)")

    # 3) kappa log-range (conditioning thrashing)
    kpos = [k for k in kappas if k > 0]
    log_range = sp.log(max(kpos)) - sp.log(min(kpos))
    print(f"kappa_log10_range: {float(log_range / sp.log(10)):.2f} decades")

    # 4) Force not monotone -- surrogate trust failures
    F_up = sum(1 for i in range(1, len(F)) if F[i] > F[i - 1] * 1.5)
    print(f"force_blowup_events: {F_up}  (F increases >1.5x)")

    # 5) Oracle budget decomposition (SOTA gap)
    neb, dimer, total = 34, 43, 77
    icfsm = 73
    print(f"oracle_total={total} icFSM_bar={icfsm} excess={total - icfsm}")
    print(f"dimer_fraction={dimer / total:.2f}  (failed bursts dominate cost)")

    # --- Symbolic: Marchildon-Zingg nugget vs observed kappa ---
    # eta = n_x * (d+1) / (kappa_max - 1) bounds cond(K+eta I) <= kappa_max
    # for unit-diagonal correlation after P-scaling.
    n_x, d, kappa_max = sp.symbols("n_x d kappa_max", positive=True)
    eta = n_x * (d + 1) / (kappa_max - 1)
    # At outer=1: ntrain=8, 3D*natoms ~ for H2PO4- roughly 5 atoms * 3 = 15 moving coords?
    # Use n_x = ntrain * (1+3N_mov) for gradient-enhanced block size proxy
    eta_num = eta.subs({n_x: 8 * (1 + 15), d: 15, kappa_max: 1e6})
    print(f"principled_eta_proxy_outer1: {float(eta_num):.3e}")
    # Observed kappa=592 at outer=1 with nugget ON -- still high; either
    # P-scaling not applied, or eta not yet active on that fit, or HS-SVD
    # masks cond without fixing the MAP theta path.

    # --- Symbolic: LOO prefers larger l than NLML on noiseless data ---
    # Toy 1D SE kernel on two points distance delta; NLML -> l->0 (Karvonen).
    # LOO predictive variance penalizes both extremes. We only assert the
    # known identity that LOO CV score uses diag(K^{-1}) terms.
    # K = [[1, r], [r, 1]], r = exp(-delta^2/(2l^2))
    r, s2 = sp.symbols("r sigma2", positive=True)
    K = sp.Matrix([[1 + s2, r], [r, 1 + s2]])
    Kinv = K.inv()
    # LOO residual variance proxy ~ 1 / Kinv_ii
    loo_var = 1 / Kinv[0, 0]
    print(f"loo_var_proxy = {sp.simplify(loo_var)}")  # (1+s2) - r^2/(1+s2) related

    # --- Wrong-path A: diverges at outer 4 with hi staying on high plateau ---
    # A bars stay ~2.0-2.5 then dimer lands 0.99; B1 dips to 1.45 then recovers 0.29
    # Difference is NOT thread count under scalefree+nugget (B1==B4 bit-identical);
    # it is presence of nugget+scalefree that keeps kappa finite and allows
    # recovery from drift. Wrong path A had kappa=0 often (missing/zero cond estimate)
    # with ls-prior false same as B1 -- wait A also had nugget. A had higher initial
    # bar 24.6 vs 6.2 -- geometry/force from different BLAS at outer 0 already!
    print()
    print("ROOT CAUSE CLASSES (geometry / force / hyper):")
    print("  G1 CI index wanders (hi=2..8) -- path not locked to geodesic TS image")
    print(
        "  F1 max_gp_F oscillates 1.8->13 -- GP forces untrustworthy; trust not binding"
    )
    print("  F2 ci_gp_F >> max_gp_F at drift (28 vs 13) -- CI not the force bottleneck")
    print(
        "  H1 kappa 592->0.5 in 5 outers -- hyper/cond thrashing; 13 refits / 11 outers"
    )
    print(
        "  H2 43 dimer calls vs 34 neb -- OCI bursts are the slow path (not GP solve)"
    )
    print("  SOTA gap: need <2 min AND <~40 neb oracles; kill failed bursts + lock CI")
    print()
    print("FIX DIRECTIONS (no magic numbers):")
    print(
        "  1. Variance-restricted inner steps (Koistinen/Raggi): halt when max_var grows"
    )
    print("  2. Lock CI to local max nearest geodesic-init progress once ci_active")
    print(
        "  3. Trapped-CI fresh local GP (84e2c737) must fire on ci_gp_F>>tol with flat omega"
    )
    print("  4. Default ls_prior=true + principled_nugget (Karvonen + Marchildon)")
    print("  5. Cap OCI burst budget / early abort on recovery-rejected (save 43->~10)")
    print("  6. Log theta, forces, image coords each outer for regression tests")


if __name__ == "__main__":
    main()
