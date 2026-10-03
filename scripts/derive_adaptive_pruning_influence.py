# SPDX-License-Identifier: MIT
"""Exact influence of removing a training observation from a GP posterior.

Adaptive pruning drops training rows whose removal changes the posterior
mean along the region of interest (the live band) by less than the noise
floor. To decide that WITHOUT refitting for every candidate, we need the
exact change from a rank-1 (scalar) or rank-(D+1) (joint energy+force
block) downdate as a closed form in the already-factored full model.

Two identities the implementation rests on.

1. SCALAR RANK-1 DOWNDATE (single observation removed).
   With C = K + Sigma the full noisy covariance, alpha = C^{-1} y, and
   P = C^{-1}, removing row j gives a posterior mean at any query x*
   that differs from the full model by

       mu(x*) - mu_{-j}(x*) = ( alpha_j / P_jj ) * ( k(x*,X) P e_j ).

   The first factor alpha_j / P_jj is exactly the leave-one-out
   residual (Rasmussen and Williams eq. 5.12); the second is the
   equivalent-kernel weight of point j at x*. So a point's band
   influence is |LOO residual| times how much the smoother leans on it
   along the band. A far-from-band outlier has a large LOO residual but
   a vanishing band weight, so it prunes; a point the band posterior
   leans on stays.

2. BLOCK DOWNDATE (a joint energy+gradient observation is D+1 rows).
   Removing the whole block J (selector columns E_J) gives

       mu(x*) - mu_{-J}(x*)
           = k(x*,X) P E_J ( E_J^T P E_J )^{-1} E_J^T alpha.

   The scalar case is E_J = e_j. The block LOO residual
   (E_J^T P E_J)^{-1} E_J^T alpha reduces to alpha_j / P_jj there.

3. VARIANCE INFLATION FROM THE SAME DOWNDATE.
   The mean is not the only thing that moves. Removing block J widens
   the posterior at x* by

       sigma^2_{-J}(x*) - sigma^2(x*)
           = w_J^T ( E_J^T P E_J )^{-1} w_J,   w_J = E_J^T P k(X,x*).

   The middle factor is a diagonal block of a positive definite
   inverse, so the form is non-negative: dropping data never sharpens a
   belief. This matters because acquisition reads the variance. A row
   can leave the predicted energy untouched and still change where the
   search looks next, so a pruning rule that scores only the mean will
   call such a row inert and then alter the acquisition sequence.

Run:  python scripts/derive_adaptive_pruning_influence.py
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import numpy as np
import sympy as sp


def check_variance_inflation_symbolic():
    """sigma^2_{-J} - sigma^2 = w^T (E^T P E)^{-1} w, and it is >= 0."""
    n = 3
    Csym = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"c{min(i, j)}{max(i, j)}"))
    kstar = sp.Matrix(1, n, lambda _, j: sp.Symbol(f"k{j}"))
    kss = sp.Symbol("kss")
    P = Csym.inv()

    for j in range(n):
        keep = [i for i in range(n) if i != j]
        var_full = kss - (kstar * P * kstar.T)[0]
        var_down = kss - (kstar[:, keep] * Csym[keep, keep].inv() * kstar[:, keep].T)[0]
        e_j = sp.zeros(n, 1)
        e_j[j] = 1
        w = (e_j.T * P * kstar.T)[0]
        formula = w * w / P[j, j]
        diff = sp.simplify(var_down - var_full - formula)
        assert diff == 0, f"variance downdate mismatch at j={j}: {diff}"
    print("variance_inflation_identity: ok")

    # Non-negativity on a concrete SPD model: w^2 / P_jj cannot be
    # negative because P is positive definite, so removing a row can
    # only widen the posterior.
    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 6))
    C = A @ A.T + 6.0 * np.eye(6)
    Pn = np.linalg.inv(C)
    k = rng.normal(size=6)
    gains = [(Pn[j] @ k) ** 2 / Pn[j, j] for j in range(6)]
    assert min(gains) >= 0.0, gains
    print("variance_inflation_nonnegative: ok")


def check_scalar_downdate_symbolic():
    # 3-point GP, fully symbolic SPD covariance and targets. Verify the
    # rank-1 downdate identity as an exact rational/symbolic equality.
    n = 3
    # Symmetric C via C = M with symbolic entries, kept symbolic (no PD
    # assumption needed: the identity is algebraic in C^{-1}).
    Csym = sp.Matrix(n, n, lambda i, j: sp.Symbol(f"c{min(i, j)}{max(i, j)}"))
    y = sp.Matrix(n, 1, lambda i, _: sp.Symbol(f"y{i}"))
    kstar = sp.Matrix(1, n, lambda _, j: sp.Symbol(f"k{j}"))

    P = Csym.inv()
    alpha = P * y
    mu_full = (kstar * alpha)[0]

    for j in range(n):
        keep = [i for i in range(n) if i != j]
        C_mj = Csym[keep, keep]
        y_mj = y[keep, :]
        k_mj = kstar[:, keep]
        mu_down = (k_mj * C_mj.inv() * y_mj)[0]

        e_j = sp.zeros(n, 1)
        e_j[j] = 1
        formula = (alpha[j] / P[j, j]) * (kstar * P * e_j)[0]

        diff = sp.simplify(mu_full - mu_down - formula)
        assert diff == 0, f"scalar downdate mismatch at j={j}: {diff}"
    print("scalar_rank1_downdate_identity: ok")

    # LOO residual identity: alpha_j / P_jj == y_j - mu_{-j}(x_j) when
    # x* = x_j (query at the removed point). Here k(x_j, X) is row j of
    # C MINUS the noise on the diagonal; for the noiseless-kernel query
    # the standard identity uses the full C row, which gives exactly the
    # LOO predictor. Check the algebraic core alpha_j/P_jj against the
    # partitioned-inverse LOO mean using C's own row j as k(x_j,.).
    for j in range(n):
        keep = [i for i in range(n) if i != j]
        C_mj = Csym[keep, keep]
        y_mj = y[keep, :]
        krow = Csym[j, keep]  # cross-covariance of point j to the rest
        mu_loo = (krow * C_mj.inv() * y_mj)[0]
        loo_resid = y[j] - mu_loo
        assert sp.simplify(loo_resid - alpha[j] / P[j, j]) == 0
    print("loo_residual_identity: ok")


def check_block_downdate_numeric():
    # Joint energy+force blocks: remove a (D+1)-row block, compare the
    # literal refit to the block-downdate formula. Fixed-seed SPD C.
    rng = np.random.default_rng(20260719)
    n_obs = 5
    d = 3
    block = d + 1  # one energy row + d gradient rows per observation
    n = n_obs * block

    A = rng.standard_normal((n, n))
    C = A @ A.T + n * np.eye(n)  # SPD
    y = rng.standard_normal(n)
    kstar = rng.standard_normal(n)  # equivalent-kernel row at some x*

    P = np.linalg.inv(C)
    alpha = P @ y
    mu_full = kstar @ alpha

    for b in range(n_obs):
        idx = list(range(b * block, (b + 1) * block))
        keep = [i for i in range(n) if i not in idx]
        mu_down = kstar[keep] @ np.linalg.solve(C[np.ix_(keep, keep)], y[keep])

        E = np.zeros((n, block))
        for c, i in enumerate(idx):
            E[i, c] = 1.0
        PEj = P @ E
        gram = E.T @ P @ E
        formula = kstar @ PEj @ np.linalg.solve(gram, E.T @ alpha)

        assert abs((mu_full - mu_down) - formula) < 1e-8, (
            f"block downdate mismatch at b={b}: {(mu_full - mu_down) - formula}"
        )
    print("block_downdate_identity: ok")

    # Influence collapses to the scalar form when block==1.
    n1 = 4
    A1 = rng.standard_normal((n1, n1))
    C1 = A1 @ A1.T + n1 * np.eye(n1)
    y1 = rng.standard_normal(n1)
    ks1 = rng.standard_normal(n1)
    P1 = np.linalg.inv(C1)
    a1 = P1 @ y1
    for j in range(n1):
        e = np.zeros(n1)
        e[j] = 1.0
        block_form = ks1 @ (P1 @ e[:, None]) * (1.0 / (e @ P1 @ e)) * (e @ a1)
        scalar_form = (a1[j] / P1[j, j]) * (ks1 @ P1 @ e)
        assert abs(block_form - scalar_form) < 1e-10
    print("block_reduces_to_scalar: ok")


def check_band_influence_is_prunable_signal():
    # A synthetic "far outlier vs near-band" contrast: build a 1D SE-GP,
    # place most points along a band and one point far away with a large
    # target (a poisoning row). Its band influence must be smaller than a
    # near-band point's, so the influence criterion prunes the outlier
    # and keeps the informative rows.
    def se(a, b, ell=0.4):
        return np.exp(-0.5 * ((a[:, None] - b[None, :]) / ell) ** 2)

    band = np.linspace(0.0, 1.0, 8)
    train = np.concatenate([np.linspace(0.05, 0.95, 6), [5.0]])  # last=outlier
    y = np.sin(3 * train)
    y[-1] = 50.0  # poisoning magnitude
    sn2 = 1e-3
    C = se(train, train) + sn2 * np.eye(train.size)
    P = np.linalg.inv(C)
    alpha = P @ y
    Kb = se(band, train)  # band-query equivalent kernel rows

    infl = np.zeros(train.size)
    for j in range(train.size):
        e = np.zeros(train.size)
        e[j] = 1.0
        w = Kb @ (P @ e)  # equivalent-kernel weight of j at each band pt
        infl[j] = abs(alpha[j] / P[j, j]) * np.max(np.abs(w))

    outlier_infl = infl[-1]
    near_infl = infl[:-1].max()
    assert outlier_infl < near_infl, (
        f"outlier influence {outlier_infl} not below near-band {near_infl}"
    )
    print(
        f"band_influence_ranks_outlier_lowest: ok "
        f"(outlier={outlier_infl:.3e}, max_near={near_infl:.3e})"
    )


if __name__ == "__main__":
    check_scalar_downdate_symbolic()
    check_variance_inflation_symbolic()
    check_block_downdate_numeric()
    check_band_influence_is_prunable_signal()
    print("ALL_CHECKS_PASS")
