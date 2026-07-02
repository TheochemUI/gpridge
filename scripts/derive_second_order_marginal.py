#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
"""Does the acquisition need the kernel's SECOND theta-derivatives, or is linear enough?

Under the Laplace theta-posterior theta ~ N(theta_MAP, H^-1) (H = NLML Hessian
from the eigenbasis fold), the marginal predictive moments of mu*(theta) admit a
Taylor hierarchy around theta_MAP:

  mean:  E[mu*]  = mu*_0 + 1/2 tr(H^-1 G2) + O(3)          G2 = d^2 mu*/d theta^2
  var :  Var[mu*] = g^T H^-1 g                              (1st order, delta method)
                  + 1/2 tr( (H^-1 G2)^2 )                   (2nd order, uses G2)
                  + O(3)

The 1st-order term needs only g = d mu*/d theta (already analytic, cheap).  The
2nd-order term needs G2, the kernel's SECOND theta-derivatives.  This script
measures, against an exact Monte-Carlo integral over the Laplace theta-posterior,
how much of the true marginal variance each order captures -- i.e. whether the
production acquisition must carry the kernel second derivatives or the linear
delta method is sufficient.

Result drives the implementation: if 1st order recovers ~the MC variance, ship the
cheap linear correction; if the 2nd-order term is large where the NLML is flat
(ill-determined theta, large H^-1), carry G2 there.
"""

from __future__ import annotations

import numpy as np

RNG = np.random.default_rng(0x2D0_5EED)


def se(Q1, Q2, ls2, le2):
    s2, e2 = np.exp(ls2), np.exp(le2)
    d2 = np.sum(Q1**2, 1)[:, None] - 2 * Q1 @ Q2.T + np.sum(Q2**2, 1)[None, :]
    return s2 * np.exp(-e2 * d2)


def mu_star(Q, y, qx, theta, noise):
    ls2, le2 = theta
    G = se(Q, Q, ls2, le2) + noise * np.eye(len(Q))
    ks = se(Q, qx[None, :], ls2, le2)[:, 0]
    return ks @ np.linalg.solve(G, y)


def nlml_hessian_fd(Q, y, theta, noise):
    def nlml(th):
        G = se(Q, Q, th[0], th[1]) + noise * np.eye(len(Q))
        L = np.linalg.cholesky(G)
        a = np.linalg.solve(L, y)
        return 0.5 * a @ a + np.sum(np.log(np.diag(L)))

    h = 1e-4
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):

            def shift(si, sj):
                t = theta.copy()
                t[i] += si * h
                t[j] += sj * h
                return nlml(t)

            H[i, j] = (shift(1, 1) - shift(1, -1) - shift(-1, 1) + shift(-1, -1)) / (
                4 * h * h
            )
    return 0.5 * (H + H.T)


def grad_hess_mu(Q, y, qx, theta, noise):
    """g = d mu*/d theta and G2 = d^2 mu*/d theta^2 by finite difference (proxy for
    the analytic kernel first/second theta-derivatives)."""
    h = 1e-4
    g = np.zeros(2)
    G2 = np.zeros((2, 2))
    f0 = mu_star(Q, y, qx, theta, noise)
    for i in range(2):
        tp = theta.copy()
        tp[i] += h
        tm = theta.copy()
        tm[i] -= h
        g[i] = (mu_star(Q, y, qx, tp, noise) - mu_star(Q, y, qx, tm, noise)) / (2 * h)
    for i in range(2):
        for j in range(2):

            def s(si, sj):
                t = theta.copy()
                t[i] += si * h
                t[j] += sj * h
                return mu_star(Q, y, qx, t, noise)

            if i == j:
                G2[i, j] = (s(1, 0) - 2 * f0 + s(-1, 0)) / (h * h)
            else:
                G2[i, j] = (s(1, 1) - s(1, -1) - s(-1, 1) + s(-1, -1)) / (4 * h * h)
    return g, 0.5 * (G2 + G2.T)


def nlml_value(Q, y, theta, noise):
    G = se(Q, Q, theta[0], theta[1]) + noise * np.eye(len(Q))
    L = np.linalg.cholesky(G)
    a = np.linalg.solve(L, y)
    return 0.5 * a @ a + np.sum(np.log(np.diag(L)))


def find_map(Q, y, noise, n_train):
    """Coarse grid + coordinate refine to a true NLML minimum (H SPD there).

    Few training points (n_train small) => flat NLML / ill-determined theta."""
    grid = np.linspace(-2.0, 2.0, 21)
    best, bt = np.inf, None
    for ls in grid:
        for le in grid:
            v = nlml_value(Q[:n_train], y[:n_train], np.array([ls, le]), noise)
            if np.isfinite(v) and v < best:
                best, bt = v, np.array([ls, le])
    for _ in range(60):  # coordinate descent refine
        for i in range(2):
            for step in (0.2, 0.05, 0.012):
                for s in (+1, -1):
                    cand = bt.copy()
                    cand[i] += s * step
                    v = nlml_value(Q[:n_train], y[:n_train], cand, noise)
                    if np.isfinite(v) and v < best:
                        best, bt = v, cand
    return bt


def run(label, flat) -> None:
    d = 3
    noise = 0.05
    # flat NLML / ill-determined theta = the few-data sequential regime where MAP
    # is least trustworthy; well-determined = more data, sharp NLML.
    n_train = 6 if flat else 40
    Q = RNG.standard_normal((n_train, d))
    # y drawn from a real GP (true lengthscale) so the NLML min is meaningful.
    Ktrue = se(Q, Q, np.log(1.0), np.log(0.6)) + noise * np.eye(n_train)
    y = np.linalg.cholesky(Ktrue) @ RNG.standard_normal(n_train)
    theta = find_map(Q, y, noise, n_train)
    H = nlml_hessian_fd(Q, y, theta, noise)
    w, V = np.linalg.eigh(0.5 * (H + H.T))
    w = np.clip(w, 1e-8, None)  # SPD floor; at a true min this is ~no-op
    Hinv = (V * (1.0 / w)) @ V.T
    Lc = np.linalg.cholesky(Hinv)
    condH = w.max() / w.min()
    print(
        f"[{label}] theta_MAP={np.round(theta, 3)}  H eig={np.round(w, 3)}  "
        f"cond(H)={condH:.1f}"
    )
    if condH > 1e6:
        # Singular NLML Hessian: theta is unidentified and the unregularized MAP
        # has run to a degenerate kernel (the regime the user flags: "MAP is not
        # best in these settings"). The Gaussian-Laplace theta-posterior is
        # meaningless here; production must regularize with the hyperparameter
        # prior (prior_parameters_gaussian/sqrtt) and/or escalate to the INLA
        # theta-quadrature. The linear correction is GATED OFF by cond(H).
        print(
            f"[{label}] cond(H) > 1e6 => MAP degenerate; Laplace correction "
            f"inapplicable, gate to theta-prior / INLA quadrature."
        )
        return

    cap1 = []
    cap2 = []
    for _ in range(60):
        qx = RNG.standard_normal(d) * 1.4
        f0 = mu_star(Q, y, qx, theta, noise)
        g, G2 = grad_hess_mu(Q, y, qx, theta, noise)
        # exact MC over the Laplace theta-posterior
        S = 4000
        samples = theta[None, :] + (Lc @ RNG.standard_normal((2, S))).T
        mus = np.array([mu_star(Q, y, qx, th, noise) for th in samples])
        var_mc = mus.var()
        var_1 = g @ (Hinv @ g)
        var_2 = var_1 + 0.5 * np.trace((Hinv @ G2) @ (Hinv @ G2))
        if var_mc > 1e-10:
            cap1.append(var_1 / var_mc)
            cap2.append(var_2 / var_mc)
    cap1 = np.array(cap1)
    cap2 = np.array(cap2)
    print(
        f"[{label}] median fraction of MC marginal variance captured:  "
        f"1st-order(g only) = {np.median(cap1):.2f}   "
        f"2nd-order(+kernel d2) = {np.median(cap2):.2f}"
    )


def main() -> int:
    print("== Second-order marginal: is g enough, or carry kernel d^2/d theta^2? ==")
    run("well-determined theta", flat=False)
    run("flat NLML / ill-determined theta", flat=True)
    print(
        "Guidance: ship the cheap 1st-order g^T H^-1 g; carry the kernel second "
        "theta-derivatives only where the captured fraction is well below 1 "
        "(flat-NLML regions), which the gate can detect from cond(H)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
