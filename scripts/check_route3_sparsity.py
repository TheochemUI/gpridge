#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
"""Route 3 premise check: is the inverse Cholesky of the SE kernel actually sparse?

Schaefer-Katzfuss-Owhadi sparse Cholesky (doi:10.1137/20M1336254) gives
O(N log^2d N) WITH BOUNDED CONDITIONING only when the inverse Cholesky factor is
approximately sparse -- the screening effect, which holds for Green's-function /
Matern (rough, finitely-differentiable) kernels. The d016 kernel is the SE /
inverse-distance kernel: infinitely smooth and GLOBAL. Smooth kernels screen
WEAKLY, so the inverse Cholesky may be dense -> Route 3 dead on arrival.

This measures, under the reverse-maximin ordering the method prescribes, the
Vecchia / KL-optimal sparse inverse-Cholesky approximation error as a function of
the neighbour count m. Viable iff small m gives small error; dead if it needs
m ~ N (dense). We test SE (smooth, the actual kernel) against Matern-1/2 (rough,
where screening is known to work) as a positive control.
"""

from __future__ import annotations

import numpy as np

RNG = np.random.default_rng(0x5A11)


def reverse_maximin_order(X):
    """Reverse-maximin ordering: last point first; each prior point maximizes the
    min distance to already-chosen (coarse-to-fine). Schaefer et al. Alg."""
    n = len(X)
    order = [0]
    dmin = np.linalg.norm(X - X[0], axis=1)
    for _ in range(1, n):
        i = int(np.argmax(dmin))
        order.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(X - X[i], axis=1))
    return np.array(order[::-1])  # fine-to-coarse reversed -> coarse first


def vecchia_sparse_invchol_error(K, X, m):
    """KL-optimal sparse inverse-Cholesky with m nearest predecessors per the
    ordering (the Vecchia / Schaefer construction). Return ||L L^T - K^-1|| rel."""
    n = len(K)
    order = reverse_maximin_order(X)
    Xo = X[order]
    Ko = K[np.ix_(order, order)]
    L = np.zeros((n, n))
    for i in range(n):
        # predecessors = up to m nearest among 0..i-1 in the ordering
        if i == 0:
            L[0, 0] = 1.0 / np.sqrt(Ko[0, 0])
            continue
        prev = np.arange(i)
        d = np.linalg.norm(Xo[prev] - Xo[i], axis=1)
        sel = prev[np.argsort(d)[:m]]
        idx = np.append(sel, i)
        Theta = Ko[np.ix_(idx, idx)]
        e = np.zeros(len(idx))
        e[-1] = 1.0
        # KL-optimal column: L[idx, i] = Theta^-1 e / sqrt(e^T Theta^-1 e)
        sol = np.linalg.solve(Theta, e)
        L[idx, i] = sol / np.sqrt(sol[-1])
    approx_prec = L @ L.T
    Kinv = np.linalg.inv(Ko)
    return np.linalg.norm(approx_prec - Kinv) / np.linalg.norm(Kinv)


def main() -> int:
    n, d = 120, 3
    X = RNG.standard_normal((n, d))
    noise = 1e-3
    d2 = np.sum(X**2, 1)[:, None] - 2 * X @ X.T + np.sum(X**2, 1)[None, :]
    r = np.sqrt(np.maximum(d2, 0.0))
    K_se = np.exp(-0.5 * d2 / 0.8**2) + noise * np.eye(n)  # smooth (d016-like)
    K_matern = (1.0 + r / 0.8) * np.exp(-r / 0.8) + noise * np.eye(
        n
    )  # rough-ish (Matern 3/2)
    K_exp = np.exp(-r / 0.8) + noise * np.eye(n)  # Matern 1/2 (roughest)

    print(f"[route3] N={n}, d={d}; rel ||L L^T - K^-1|| vs neighbour count m")
    print(
        f"{'m':>4} {'SE (d016-like)':>16} {'Matern3/2':>12} {'Matern1/2':>12}  fill%@m"
    )
    for m in (4, 8, 16, 32, 64, n - 1):
        e_se = vecchia_sparse_invchol_error(K_se, X, m)
        e_m32 = vecchia_sparse_invchol_error(K_matern, X, m)
        e_m12 = vecchia_sparse_invchol_error(K_exp, X, m)
        fill = 100.0 * min(m + 1, n) / n
        print(f"{m:>4} {e_se:>16.2e} {e_m32:>12.2e} {e_m12:>12.2e}  {fill:>6.1f}")
    print(
        "\nVerdict: Route 3 viable for the SE/inverse-distance kernel iff the SE column "
        "reaches small error at small m (sparse). If SE needs m~N while Matern1/2 is "
        "already accurate at small m, screening fails for the smooth kernel -> Route 3 dead."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
