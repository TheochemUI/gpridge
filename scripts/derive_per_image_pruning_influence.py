# SPDX-License-Identifier: MIT
"""Per-image pruning: the single-point influence restriction and the
disjointness fact that makes the double-GP archive necessary.

The session-level pruner scores a row by its maximum posterior-mean
shift over EVERY band point (derive_adaptive_pruning_influence.py).
The per-image pruner (Session.h pruneAdaptiveAtPoint) restricts the
same exact downdate to ONE band point: image i keeps a row only if its
removal can move image i's own posterior energy by one noise sigma.

Two claims the implementation rests on, both checked here:

1. RESTRICTION IDENTITY. The single-point influence is the whole-band
   influence formula evaluated on the one-row query set: no new
   formula, the same block downdate with k(x*,X) a single row. Checked
   symbolically (exact) by comparing the one-point evaluation of the
   band formula against the literal one-point refit difference.

2. DISJOINTNESS WITNESS. Influence is query-dependent: there exist
   rows prunable at one band point (influence below sigma) and
   essential at another (influence above sigma). Hence the global set
   and the per-image sets legitimately diverge, a globally-pruned row
   may still be exactly what one image's model needs, and pruning
   without the readcon-db archive would destroy data some image model
   can still use. Checked numerically with a seeded SE-GP by
   exhibiting such a row and printing the two influences.

Run:  python scripts/derive_per_image_pruning_influence.py
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import numpy as np
import sympy as sp


def check_single_point_restriction_symbolic():
    # 3-point GP, symbolic covariance and targets. The influence of
    # removing row j evaluated at ONE query point must equal the exact
    # one-point refit difference -- the band formula with a single
    # query row, no separate derivation.
    n = 3
    Csym = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"c{min(i,j)}{max(i,j)}"))
    y = sp.Matrix(n, 1, lambda i, _: sp.Symbol(f"y{i}"))
    kstar = sp.Matrix(1, n, lambda _, j: sp.Symbol(f"k{j}"))  # one point

    P = Csym.inv()
    alpha = P * y
    mu_full = (kstar * alpha)[0]

    for j in range(n):
        keep = [i for i in range(n) if i != j]
        mu_down = (kstar[:, keep] * Csym[keep, keep].inv() * y[keep, :])[0]

        e_j = sp.zeros(n, 1)
        e_j[j] = 1
        formula = (alpha[j] / P[j, j]) * (kstar * P * e_j)[0]

        assert sp.simplify(mu_full - mu_down - formula) == 0, (
            f"single-point restriction mismatch at j={j}"
        )
    print("single_point_restriction_identity: ok")


def check_per_image_disjointness_witness():
    # Seeded SE-GP with two well-separated band points A and B and a
    # training row sitting under B but far from A. Its influence at A
    # must fall below the noise sigma (image A prunes it) while its
    # influence at B stays above (image B keeps it). One seeded
    # counterexample is enough: it proves the per-image active sets
    # legitimately diverge from each other and from the global set.
    def se(a, b, ell=0.25):
        return np.exp(-0.5 * ((a[:, None] - b[None, :]) / ell) ** 2)

    train = np.array([0.0, 0.1, 0.2, 2.0, 2.1])  # last two live near B
    y = np.sin(3 * train) + np.array([0.0, 0.0, 0.0, 0.8, -0.6])
    sn2 = 1e-4
    sigma = np.sqrt(sn2)

    C = se(train, train) + sn2 * np.eye(train.size)
    P = np.linalg.inv(C)
    alpha = P @ y

    point_a = np.array([0.1])   # image A's band point
    point_b = np.array([2.05])  # image B's band point
    ka = se(point_a, train)[0]
    kb = se(point_b, train)[0]

    j = 4  # the row at x=2.1: under B, far from A
    e = np.zeros(train.size)
    e[j] = 1.0
    loo = alpha[j] / P[j, j]
    infl_a = abs(loo * (ka @ P @ e))
    infl_b = abs(loo * (kb @ P @ e))

    # Cross-check both against the literal one-point refits.
    keep = [i for i in range(train.size) if i != j]
    for point, infl in ((point_a, infl_a), (point_b, infl_b)):
        k_full = se(point, train)[0]
        mu_full = k_full @ alpha
        mu_down = k_full[keep] @ np.linalg.solve(
            C[np.ix_(keep, keep)], y[keep]
        )
        assert abs(abs(mu_full - mu_down) - infl) < 1e-10

    assert infl_a < sigma < infl_b, (
        f"witness failed: infl_A={infl_a:.3e}, sigma={sigma:.3e}, "
        f"infl_B={infl_b:.3e}"
    )
    print(
        f"per_image_disjointness_witness: ok "
        f"(infl_A={infl_a:.3e} < sigma={sigma:.3e} < infl_B={infl_b:.3e})"
    )


if __name__ == "__main__":
    check_single_point_restriction_symbolic()
    check_per_image_disjointness_witness()
    print("ALL_CHECKS_PASS")
