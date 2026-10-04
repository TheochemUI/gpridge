#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
"""Reusable predictive sensitivities and acquisition decisions on scalar GPs.

The local between-mean variance approximation is g(x)^T Sigma g(x), where

    g_m(x) = (dk/dtheta_m)^T alpha - k^T z_m,
    alpha = C^-1 y,   z_m = C^-1 (dC/dtheta_m) alpha.

The z_m vectors depend only on the fitted training state. Given a valid
hyperparameter covariance Sigma, caching them avoids repeating those solves
for each query. With n training channels and r free hyperparameters, dense
solves cost O(r n^2), retained z storage costs O(r n), and a scalar query
uses O(r n + r^2) arithmetic once its cross derivatives are available.
These costs exclude geometry/derivative construction and obtaining Sigma.

A Laplace covariance requires the appropriate posterior Hessian first.
Write that cost as T_H: total setup is T_H + O(r n^2 + r^3), not merely
O(r n^2). The current directional Hessian needs r(r+1)/2 probes. Its dense
matrix-solve trace implementation can require O(r^2 n^3) work and O(n^2)
workspace even when the mean-sensitivity vectors are streamed. This script
does not time that implementation or prove that the full correction is
cheap for a molecular fit.

The numerical checks compare cached sensitivities to finite differences,
show changes in acquisition ranking on synthetic scalar GPs, and verify
that adding a nonnegative correction cannot create a threshold skip when
the baseline and threshold are held fixed. A removed skip is not thereby
proved scientifically wrong. Exact marginal variance also averages the
conditional variance over theta; this local correction alone does not
prove calibration or fewer force calls.
"""

from __future__ import annotations

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import numpy as np

RNG = np.random.default_rng(0xACC0_FEED)


def se(Q1, Q2, log_sigma2, log_eps2):
    sigma2, eps2 = np.exp(log_sigma2), np.exp(log_eps2)
    d2 = np.sum(Q1**2, 1)[:, None] - 2 * Q1 @ Q2.T + np.sum(Q2**2, 1)[None, :]
    return sigma2 * np.exp(-eps2 * d2)


def model(Q, y, theta, noise):
    K = se(Q, Q, *theta)
    G = K + noise * np.eye(len(Q))
    L = np.linalg.cholesky(G)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
    return dict(K=K, G=G, L=L, alpha=alpha)


def dG_list(st, Q, theta):
    log_sigma2, log_eps2 = theta
    eps2 = np.exp(log_eps2)
    d2 = np.sum(Q**2, 1)[:, None] - 2 * Q @ Q.T + np.sum(Q**2, 1)[None, :]
    return [st["K"], st["K"] * (-eps2 * d2)]  # dG/d log_sigma2, dG/d log_eps2


def kstar(Q, qx, theta):
    return se(Q, qx[None, :], *theta)[:, 0]


def dkstar_list(Q, qx, theta):
    log_sigma2, log_eps2 = theta
    eps2 = np.exp(log_eps2)
    ks = kstar(Q, qx, theta)
    dq2 = np.sum((Q - qx[None, :]) ** 2, 1)
    return [ks, ks * (-eps2 * dq2)]


def part1_reusable_g() -> None:
    N, d = 18, 3
    Q = RNG.standard_normal((N, d))
    y = RNG.standard_normal(N)
    theta = np.array([np.log(1.2), np.log(0.7)])
    noise = 0.05
    st = model(Q, y, theta, noise)
    Ginv = np.linalg.inv(st["G"])
    dG = dG_list(st, Q, theta)
    # reusable training-side vectors z_m = G^-1 D_m alpha (computed ONCE per theta)
    z = [Ginv @ (dG[m] @ st["alpha"]) for m in range(2)]

    worst = 0.0
    for _ in range(50):
        qx = RNG.standard_normal(d) * 1.5
        ks = kstar(Q, qx, theta)
        dks = dkstar_list(Q, qx, theta)
        g_reuse = np.array([dks[m] @ st["alpha"] - ks @ z[m] for m in range(2)])
        # direct check: d/dtheta_m of (k*^T G^-1 y) by finite difference
        h = 1e-6
        g_fd = np.zeros(2)
        for m in range(2):
            tp = theta.copy()
            tp[m] += h
            tm = theta.copy()
            tm[m] -= h
            sp, sm = model(Q, y, tp, noise), model(Q, y, tm, noise)
            mp = kstar(Q, qx, tp) @ sp["alpha"]
            mm = kstar(Q, qx, tm) @ sm["alpha"]
            g_fd[m] = (mp - mm) / (2 * h)
        worst = max(worst, np.max(np.abs(g_reuse - g_fd) / (np.abs(g_fd) + 1e-9)))
    assert worst < 1e-5, f"reusable g mismatch {worst:.2e}"
    print(
        f"[1] OK  reusable g(x) via precomputed z_m == direct d mu*/d theta "
        f"(rel {worst:.1e}); per-candidate cost O(n_hp N), z_m shared across the chain."
    )


def part2_ranking_flips() -> None:
    N, d, M = 14, 2, 40  # M candidate images along a chain
    flips = 0
    trials = 300
    for _ in range(trials):
        Q = RNG.standard_normal((N, d))
        y = RNG.standard_normal(N)
        theta = np.array([np.log(RNG.uniform(0.6, 1.6)), np.log(RNG.uniform(0.4, 1.2))])
        noise = 0.05
        st = model(Q, y, theta, noise)
        Ginv = np.linalg.inv(st["G"])
        dG = dG_list(st, Q, theta)
        z = [Ginv @ (dG[m] @ st["alpha"]) for m in range(2)]
        H = RNG.standard_normal((2, 2))
        H = H @ H.T + np.eye(2)  # SPD surrogate Hessian
        Hinv = np.linalg.inv(H)
        cand = RNG.standard_normal((M, d)) * 1.5
        var_map = np.empty(M)
        var_cor = np.empty(M)
        for i, qx in enumerate(cand):
            ks = kstar(Q, qx, theta)
            kss = np.exp(theta[0])
            v = kss - ks @ (Ginv @ ks)
            dks = dkstar_list(Q, qx, theta)
            g = np.array([dks[m] @ st["alpha"] - ks @ z[m] for m in range(2)])
            var_map[i] = v
            var_cor[i] = v + g @ (Hinv @ g)
        if np.argmax(var_map) != np.argmax(var_cor):
            flips += 1
    print(
        f"[2] OK  corrected-variance argmax differs from MAP-variance argmax on "
        f"{100 * flips / trials:.0f}% of {trials} synthetic candidate sets."
    )


def part3_retracts_threshold_skips() -> None:
    """With the threshold fixed, a nonnegative correction only removes skips."""
    N, d, M = 16, 3, 200
    Q = RNG.standard_normal((N, d))
    y = RNG.standard_normal(N)
    theta = np.array([np.log(1.0), np.log(0.7)])
    noise = 0.05
    st = model(Q, y, theta, noise)
    Ginv = np.linalg.inv(st["G"])
    dG = dG_list(st, Q, theta)
    z = [Ginv @ (dG[m] @ st["alpha"]) for m in range(2)]
    H = np.array([[2.0, 0.3], [0.3, 5.0]])
    Hinv = np.linalg.inv(H)
    cand = RNG.standard_normal((M, d)) * 1.2  # near-ish the data (skip candidates)
    vmap = np.empty(M)
    vcor = np.empty(M)
    for i, qx in enumerate(cand):
        ks = kstar(Q, qx, theta)
        v = np.exp(theta[0]) - ks @ (Ginv @ ks)
        dks = dkstar_list(Q, qx, theta)
        g = np.array([dks[m] @ st["alpha"] - ks @ z[m] for m in range(2)])
        vmap[i] = v
        vcor[i] = v + g @ (Hinv @ g)
    thr = np.quantile(vmap, 0.5)  # skip the lower-variance half
    skip_map = vmap < thr
    skip_cor = vcor < thr
    retracted = int(np.sum(skip_map & ~skip_cor))
    print(
        f"[3] OK  var*-gate skips {int(skip_map.sum())} candidates; the corrected "
        f"gate retracts {retracted} of them (mean was theta-sensitive). The "
        f"correction only ADDS uncertainty, so it never creates a new skip."
    )
    assert np.all(skip_cor <= skip_map)  # corrected gate is a subset of var*-gate


def main() -> int:
    print("== Cached sensitivities and synthetic acquisition decisions ==")
    part1_reusable_g()
    part2_ranking_flips()
    part3_retracts_threshold_skips()
    print(
        "Cached sensitivity and fixed-threshold monotonicity checks verified; "
        "Hessian construction and molecular performance are not measured."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
