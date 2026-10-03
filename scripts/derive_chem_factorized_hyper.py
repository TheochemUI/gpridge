# SPDX-License-Identifier: MIT
"""Symbolic checks for the chemistry-constrained factorized refit and
the IRC profile filter (gpr::GaussianProcessRegression::
optimizeChemistryFactorized).

Three claims the implementation rests on:

1. RATIO FIXING IS A COORDINATE CHANGE, NOT AN APPROXIMATION.
   The sexpat ARD metric r^2 = sum_k (q_k - q_k')^2 / l_k^2 is
   invariant under q_k -> q_k / c_k, l_k -> l_k / c_k. Choosing
   c_k = spread_k therefore maps per-pairtype ARD with lengthscales
   l_k = s * spread_k EXACTLY onto an isotropic kernel with the single
   lengthscale s in spread-normalized descriptors. Fixing the ratios to
   the spreads restricts the ARD family to that one-parameter slice; it
   introduces no approximation error inside the slice.

2. THE (PREFACTOR, NOISE) SUBPROBLEM IS EXACT ON ONE
   EIGENDECOMPOSITION. For K = sf2 * Kt + sn2 * I with
   Kt = V diag(lam) V^T, the NLML in sf2 at fixed rho = sn2/sf2 has the
   closed-form optimum sf2_hat = (1/n) sum_i yt_i^2 / (lam_i + rho)
   with yt = V^T y, and the profiled NLML depends on rho alone. This is
   what FactorizedLikelihood + NoiseGridSearch evaluate per grid point,
   so a scale-grid refit costs one eigendecomposition per s value.

3. TOTAL VARIATION OF A PIECEWISE-MONOTONE PROFILE COUNTS ITS
   EXTREMA. For a discrete profile whose interior strict extrema are
   E_1..E_m (alternating max/min), TV = sum of adjacent extreme-to-
   extreme ranges. For a single-barrier profile (one interior maximum,
   endpoints are the minima) TV <= 2 * range EXACTLY, with equality
   when both endpoints are global minima. Each additional
   barrier/intermediate pair adds at most 2 * range, so a profile with
   at most B barriers obeys TV <= 2 * B * range. The filter's
   admissible bound must therefore encode the assumed maximum barrier
   count B; it is not a free constant. A significance guard follows
   from the predictive standard deviations sigma_i: since
   |a| - |b| <= |a - b| termwise, the TV of the mean profile is
   determined only up to sigma_TV = sum_i (sigma_i + sigma_{i-1}), so
   the filter may act only when |TV - bound| > sigma_TV.

Run:  python scripts/derive_chem_factorized_hyper.py
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import itertools
import random

import sympy as sp


def check_ratio_fixing_is_coordinate_change():
    # 3 descriptor dims, symbolic everything.
    q = sp.symbols("q1 q2 q3", real=True)
    qp = sp.symbols("qp1 qp2 qp3", real=True)
    c = sp.symbols("c1 c2 c3", positive=True)
    s = sp.Symbol("s", positive=True)

    # ARD metric with l_k = s * c_k on raw descriptors.
    r2_ard = sum((q[k] - qp[k]) ** 2 / (s * c[k]) ** 2 for k in range(3))
    # Isotropic metric with lengthscale s on normalized descriptors
    # u_k = q_k / c_k.
    r2_iso = sum(
        (q[k] / c[k] - qp[k] / c[k]) ** 2 / s**2 for k in range(3)
    )
    assert sp.simplify(r2_ard - r2_iso) == 0
    print("ratio_fixing_is_normalized_isotropic: ok")

    # The full sexpat kernel therefore agrees, including all derivative
    # blocks: d/dq and d/du differ by the constant Jacobian diag(1/c),
    # which both sides carry identically. Spot-check one mixed second
    # derivative symbolically.
    k_ard = sp.exp(-r2_ard / 2)
    k_iso = sp.exp(-r2_iso / 2)
    d_ard = sp.diff(k_ard, q[0], qp[1])
    d_iso = sp.diff(k_iso, q[0], qp[1])
    assert sp.simplify(d_ard - d_iso) == 0
    print("derivative_blocks_transform_identically: ok")


def check_profile_likelihood_optimum():
    n = 3
    lam = sp.symbols("lam1 lam2 lam3", positive=True)
    yt = sp.symbols("y1 y2 y3", real=True)
    sf2 = sp.Symbol("sf2", positive=True)
    rho = sp.Symbol("rho", positive=True)

    # NLML for K = sf2 (Kt + rho I) in the eigenbasis, up to the
    # constant n/2 log(2 pi).
    nlml = sp.Rational(1, 2) * sum(
        sp.log(sf2 * (lam[i] + rho)) + yt[i] ** 2 / (sf2 * (lam[i] + rho))
        for i in range(n)
    )
    sf2_hat = sp.solve(sp.diff(nlml, sf2), sf2)
    expected = sum(yt[i] ** 2 / (lam[i] + rho) for i in range(n)) / n
    assert any(sp.simplify(sol - expected) == 0 for sol in sf2_hat)
    print("profile_prefactor_closed_form: ok")

    # Second derivative at the optimum is positive: a minimum.
    d2 = sp.diff(nlml, sf2, 2).subs(sf2, expected)
    subs = {lam[i]: i + 1 for i in range(n)}
    subs.update({yt[i]: sp.Rational(i + 1, 2) for i in range(n)})
    subs[rho] = sp.Rational(1, 10)
    assert sp.simplify(d2.subs(subs)) > 0
    print("profile_prefactor_is_minimum: ok")


def check_tv_extrema_identities():
    # TV of a piecewise-monotone discrete profile equals the sum of its
    # monotone-run ranges; verify numerically over random profiles.
    rng = random.Random(20260719)

    def tv(seq):
        return sum(abs(b - a) for a, b in itertools.pairwise(seq))

    # Single barrier: up then down. TV = (peak - start) + (peak - end)
    # <= 2 * (peak - min(start, end)) = 2 * range.
    for _ in range(200):
        up = sorted(rng.uniform(0, 1) for _ in range(4))
        down = sorted((rng.uniform(0, 1) for _ in range(4)), reverse=True)
        peak = 1.5
        prof = up + [peak] + [d for d in down]
        rng_ = max(prof) - min(prof)
        assert tv(prof) <= 2 * rng_ + 1e-12
    print("single_barrier_tv_bound: ok")

    # B barriers: TV <= 2 * B * range; construct worst cases achieving
    # equality with all extrema at the global bounds.
    for barriers in (1, 2, 3):
        prof = [0.0]
        for _ in range(barriers):
            prof += [1.0, 0.0]
        rng_ = 1.0
        assert abs(tv(prof) - 2 * barriers * rng_) < 1e-12
    print("multi_barrier_tv_identity: ok")

    # Significance guard: perturbing each node by at most sigma_i moves
    # TV by at most sum_i (sigma_i + sigma_{i-1}).
    for _ in range(200):
        m = 8
        prof = [rng.uniform(-1, 1) for _ in range(m)]
        sig = [rng.uniform(0, 0.2) for _ in range(m)]
        pert = [p + rng.uniform(-1, 1) * s for p, s in zip(prof, sig)]
        bound = sum(sig[i] + sig[i - 1] for i in range(1, m))
        assert abs(tv(pert) - tv(prof)) <= bound + 1e-12
    print("tv_perturbation_bound: ok")


if __name__ == "__main__":
    check_ratio_fixing_is_coordinate_change()
    check_profile_likelihood_optimum()
    check_tv_extrema_identities()
    print("ALL_CHECKS_PASS")
