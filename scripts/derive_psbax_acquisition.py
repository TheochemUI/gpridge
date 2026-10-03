#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13", "numpy>=1.26"]
# ///
"""Symbolic + numeric derivation for the PS-BAX oracle-target acquisition.

Backs gpr/neb/oie/AcquisitionPolicy.cpp (selectPsBaxOracleTarget).

PS-BAX (Cheng et al., NeurIPS 2024, arXiv:2410.20596) specializes InfoBAX
(Neiswanger et al., ICML 2021, arXiv:2104.09460) to the executed algorithm. For
the discrete NEB saddle algorithm (highest-energy interior image), the per-image
score is
    score_i = p_i * sigma_i,
where p_i = P(image i is the argmax-saddle under e ~ N(mu, K_post)) is the
executed-algorithm output distribution and sigma_i = sqrt(K_post(i,i)).

(a) NON-DEGENERACY UNDER A FLAT MARGINAL DIAGONAL.
    The MAP MaxVariance acquisition sees only diag(K_post); a flat diagonal ties
    every image and stalls. p_i is NOT a function of the diagonal alone: it is a
    functional of the full law N(mu, K_post). With a constant diagonal it still
    varies because the argmax distribution responds to (i) structure in the mean
    mu and (ii) the OFF-diagonal correlations of K_post. The law of total
    variance makes the mechanism precise: for the saddle event B,
        Var(e_i) = E_B[Var(e_i|B)] + Var_B(E[e_i|B]),
    and the between-group term Var_B(E[e_i|B]) -- the InfoBAX information the
    oracle resolves -- is positive exactly when p is non-degenerate, which holds
    even when every Var(e_i) (the diagonal) is identical.

(b) DETERMINISM of the eigen-sqrt sampler. K_post = V diag(lam) V^T is PSD up to
    roundoff; A = V diag(sqrt(max(lam,0))) is the robust square root with
    A A^T = clamp(K_post). With e = mu + A z, z ~ N(0,I) seeded by a counter,
    identical (mu, K_post, seed) give identical samples, p, score and pick.

Run:  pixi run -e symbolic python scripts/derive_psbax_acquisition.py
"""

from __future__ import annotations

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import numpy as np
import sympy as sp


# --- C++ parity: eigen-sqrt sampler + score (mirror selectPsBaxOracleTarget) -


def psbax_select(mu: np.ndarray, K_post: np.ndarray, num_samples: int, seed: int):
    """Mirror of selectPsBaxOracleTarget: eigen sqrt, argmax-saddle counting,
    score_i = p_i * sigma_i, deterministic mt19937_64-style draw order."""
    m = mu.shape[0]
    Ksym = 0.5 * (K_post + K_post.T)
    lam, V = np.linalg.eigh(Ksym)
    sqrt_lam = np.sqrt(np.clip(lam, 0.0, None))
    A = V * sqrt_lam[None, :]  # V diag(sqrt lam)

    rng = np.random.default_rng(seed)
    counts = np.zeros(m, dtype=np.int64)
    S = max(num_samples, 1)
    for _ in range(S):
        z = rng.standard_normal(m)
        e = mu + A @ z
        counts[int(np.argmax(e))] += 1  # highest interior image = discrete saddle
    p = counts / float(S)
    sigma = np.sqrt(np.clip(np.diag(K_post), 0.0, None))
    score = p * sigma
    return p, score, int(np.argmax(score)), A


# --- (a) law of total variance / non-degeneracy ----------------------------


def check_total_variance_identity() -> None:
    """Symbolic law of total variance on a 2-outcome saddle mixture.
    Var(e) = E_B[Var(e|B)] + Var_B(E[e|B]); between-term > 0 iff p in (0,1)
    and the conditional means differ."""
    p = sp.symbols("p", positive=True)  # P(B=1), with P(B=0)=1-p
    mu0, mu1, v0, v1 = sp.symbols("mu0 mu1 v0 v1", real=True)
    q = 1 - p

    EB_var = q * v0 + p * v1  # E_B[Var(e|B)]
    mean = q * mu0 + p * mu1  # E[e]
    Var_B_mean = q * (mu0 - mean) ** 2 + p * (mu1 - mean) ** 2  # between-group

    # Total variance via the mixture's raw second moment.
    E_e2 = q * (v0 + mu0**2) + p * (v1 + mu1**2)
    total = E_e2 - mean**2
    assert sp.simplify(total - (EB_var + Var_B_mean)) == 0
    print("  [p1] Var(e) = E_B[Var|B] + Var_B(E[e|B])  (symbolic):      PASS")

    # Between-group term factors to p(1-p)(mu1-mu0)^2: positive iff the saddle
    # distribution is non-degenerate (0<p<1) AND conditional means differ.
    between = sp.factor(sp.simplify(Var_B_mean))
    assert sp.simplify(between - p * (1 - p) * (mu1 - mu0) ** 2) == 0
    print("  [p2] between-group term = p(1-p)(mu1-mu0)^2 > 0 iff p in (0,1): PASS")


def check_flat_diagonal_nondegenerate() -> None:
    """Numeric: flat diagonal K_post, structured mean OR off-diagonal -> p_i
    non-uniform, while MaxVariance (diag only) ties every image."""
    m = 7
    # Fixture A: flat unit diagonal + a hump mean (a realistic NEB band shape).
    mu_hump = np.array([0.0, 0.4, 0.9, 1.3, 0.9, 0.4, 0.0])
    Kc = 0.6  # constant off-diagonal correlation, exchangeable
    K_A = np.full((m, m), Kc)
    np.fill_diagonal(K_A, 1.0)
    assert np.allclose(np.diag(K_A), 1.0)  # flat marginal diagonal
    pA, scoreA, pickA, _ = psbax_select(mu_hump, K_A, num_samples=20000, seed=1)
    assert np.ptp(np.diag(K_A)) == 0.0  # MaxVariance sees a tie...
    assert np.ptp(pA) > 0.1, f"p not structured by mean: ptp={np.ptp(pA)}"
    assert pA.argmax() == 3, f"modal saddle should be the hump peak: {pA}"
    print(
        f"  [p3] flat diag + hump mean: p non-uniform (peak img {pA.argmax()}), "
        "MaxVariance ties:  PASS"
    )

    # Fixture B: flat unit diagonal + FLAT mean + non-exchangeable (Toeplitz/AR1)
    # off-diagonal. Pure off-diagonal effect: edge vs interior images get
    # different argmax probabilities though every marginal is identical.
    mu_flat = np.zeros(m)
    idx = np.arange(m)
    rho = 0.8
    K_B = rho ** np.abs(idx[:, None] - idx[None, :])  # AR(1) Toeplitz, unit diag
    assert np.allclose(np.diag(K_B), 1.0)
    pB, scoreB, pickB, _ = psbax_select(mu_flat, K_B, num_samples=200000, seed=2)
    assert np.ptp(np.diag(K_B)) == 0.0
    assert np.ptp(pB) > 0.02, f"off-diagonal structure did not break the tie: p={pB}"
    # Symmetric AR(1) + flat mean: the two end images are the most probable
    # argmax (least-correlated extremes), interior images suppressed.
    assert pB[0] > pB[m // 2] and pB[-1] > pB[m // 2], (
        f"edges not favored under AR(1): {pB}"
    )
    print(
        "  [p4] flat diag + flat mean + AR(1) off-diag: p non-uniform "
        "(edges favored), MaxVariance ties:  PASS"
    )

    # The MaxVariance baseline tie is explicit: all diagonal scores equal.
    mv_scores_A = np.diag(K_A)
    mv_scores_B = np.diag(K_B)
    assert np.ptp(mv_scores_A) == 0.0 and np.ptp(mv_scores_B) == 0.0
    print("  [p5] MaxVariance score == diag(K_post) ties on both fixtures: PASS")


# --- (b) determinism of the eigen-sqrt sampler -----------------------------


def check_determinism() -> None:
    rng = np.random.default_rng(99)
    m = 6
    mu = rng.standard_normal(m)
    B = rng.standard_normal((m, m))
    K_post = B @ B.T + 0.1 * np.eye(m)  # SPD

    p1, s1, k1, A1 = psbax_select(mu, K_post, num_samples=5000, seed=42)
    p2, s2, k2, A2 = psbax_select(mu, K_post, num_samples=5000, seed=42)
    assert np.array_equal(p1, p2) and np.array_equal(s1, s2) and k1 == k2
    print("  [p6] identical (mu,K_post,seed) -> identical p,score,pick:  PASS")

    # Different seed generally perturbs the empirical p (sampler is live).
    p3, _, _, _ = psbax_select(mu, K_post, num_samples=5000, seed=43)
    assert not np.array_equal(p1, p3)
    print("  [p7] different seed perturbs empirical p (sampler is live): PASS")

    # Eigen sqrt reconstructs the (clamped) covariance: A A^T == sym(K_post).
    assert np.allclose(A1 @ A1.T, 0.5 * (K_post + K_post.T), atol=1e-10)
    print("  [p8] A A^T == sym(K_post)  (eigen sqrt is a valid root):    PASS")

    # PSD-up-to-roundoff guard: a rank-deficient K_post (zero eigenvalue, the
    # flat/collapsed-variance case) still yields a real root via the clamp,
    # where a Cholesky factor would fail.
    Kdef = np.outer(np.ones(m), np.ones(m))  # rank 1, singular
    _, _, _, Ad = psbax_select(np.zeros(m), Kdef, num_samples=10, seed=7)
    assert np.all(np.isfinite(Ad))
    assert np.allclose(Ad @ Ad.T, Kdef, atol=1e-10)
    print("  [p9] rank-deficient K_post: clamped eigen root stays real:  PASS")


def main() -> None:
    print("(a) law of total variance / non-degeneracy under flat diagonal")
    check_total_variance_identity()
    check_flat_diagonal_nondegenerate()
    print("(b) determinism of the eigen-sqrt sampler")
    check_determinism()
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
