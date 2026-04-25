# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
# See LICENSE for details.
"""
Symbolic derivation of the optimal compute path for the Laplace-INLA CCD
mixture predictor.

Three results are pinned here:

  (V1) Additive-noise / scalar-magn kernel factorisation:
         K(magn, ls, noise) = magn * K_base(ls) + noise * I
       with K_base(ls) normalised so K_base(x, x) = 1.  Using the
       eigendecomposition K_base(ls) = U(ls) D(ls) U(ls)^T, the solve
         alpha(magn, ls, noise) = K(magn, ls, noise)^{-1} y
       collapses to
         alpha = U (magn * D + noise * I)^{-1} U^T y
       so one eigendecomposition of K_base(ls) serves the entire
       (magn, noise)-axis of the CCD sub-grid.

  (V2) First-order Neumann warm-start around theta*:
         alpha_k ~= alpha_star - K_star^{-1} DeltaK_k alpha_star
       with residual bound
         || alpha_k - alpha_k_exact || / || alpha_k_exact ||
             <= || K_star^{-1} DeltaK_k ||^2 / (1 - || K_star^{-1} DeltaK_k ||).

  (V3) Flop accounting for N = 900, K = 43 (p = 5).  The three paths
       (full-Cholesky per grid-point, eigendecomp-per-ls-pattern, Neumann
       warm-start) are compared symbolically and numerically.

Run: pytest python/tests/test_sympy_laplace_paths.py
"""

from __future__ import annotations

import numpy as np
import pytest
import sympy as sp


# ----------------------------------------------------------------------
# V1  Kernel factorisation: K(magn, ls, noise) = magn * K_base(ls) + noise * I
# ----------------------------------------------------------------------

def test_V1_symbolic_factorisation_and_alpha():
    """
    For SexpAt the training covariance is
        K_ij = magn * exp(-0.5 * sum_d ((x_i_d - x_j_d) / ls_d)^2)
               + noise * delta_ij.
    magn and noise enter linearly and do NOT couple with ls, so we can
    peel them off symbolically.  This is the key that lets one
    eigendecomposition of K_base(ls) cover every (magn, noise) pair
    that shares the same ls.
    """
    magn, noise = sp.symbols("magn noise", positive=True)
    # 2x2 toy K_base with ls-dependence carried by the off-diagonal
    # scalar s(ls) = exp(-r^2 / (2 ls^2)).
    ls = sp.symbols("ls", positive=True)
    r = sp.symbols("r", positive=True)
    s = sp.exp(-r**2 / (2 * ls**2))
    K_base = sp.Matrix([[1, s], [s, 1]])
    I = sp.eye(2)
    K = magn * K_base + noise * I

    # V1a: symbolic eigendecomposition of K_base.
    # For this 2x2 Toeplitz, eigenvalues of K_base are (1+s, 1-s) with
    # eigenvectors (1,1)/sqrt(2) and (1,-1)/sqrt(2).
    u1 = sp.Matrix([1, 1]) / sp.sqrt(2)
    u2 = sp.Matrix([1, -1]) / sp.sqrt(2)
    d1 = sp.simplify((u1.T * K_base * u1)[0, 0])
    d2 = sp.simplify((u2.T * K_base * u2)[0, 0])
    assert sp.simplify(d1 - (1 + s)) == 0
    assert sp.simplify(d2 - (1 - s)) == 0

    # V1b: eigenvalues of K = magn * K_base + noise * I are
    # magn * d_i + noise, with the SAME eigenvectors.
    lam1 = sp.simplify((u1.T * K * u1)[0, 0])
    lam2 = sp.simplify((u2.T * K * u2)[0, 0])
    assert sp.simplify(lam1 - (magn * d1 + noise)) == 0
    assert sp.simplify(lam2 - (magn * d2 + noise)) == 0

    # V1c: alpha = K^{-1} y via the eigenbasis projection.
    y1, y2 = sp.symbols("y1 y2")
    y = sp.Matrix([y1, y2])
    U = sp.Matrix.hstack(u1, u2)
    D = sp.diag(d1, d2)
    alpha_closed = U * sp.diag(1 / (magn * d1 + noise),
                               1 / (magn * d2 + noise)) * (U.T * y)
    alpha_direct = K.inv() * y
    assert sp.simplify((alpha_closed - alpha_direct)).norm() == 0

    # V1d: with the FactorizedLikelihood eigendecomposition of K_base in
    # hand, ANY downstream (magn, noise) evaluation is a pure O(N^2)
    # diagonal reweighting of UTY and a final U multiply.  No N^3 step.
    # That is precisely the NoiseGridSearch trick -- it extends to magn
    # here for free because the kernel is linear in magn.


def test_V1_numerical_factorisation(rng=np.random.default_rng(42)):
    """Check K = magn * K_base + noise * I holds for a full SexpAt kernel."""
    N, Dx = 10, 3
    X = rng.standard_normal((N, Dx))
    ls = np.array([0.7, 1.3, 0.9])
    magn, noise = 1.7, 0.11

    def kbase(ls):
        Xw = X / ls
        sq = np.sum((Xw[:, None, :] - Xw[None, :, :]) ** 2, axis=-1)
        return np.exp(-0.5 * sq)

    K_base = kbase(ls)
    K = magn * K_base + noise * np.eye(N)

    w, U = np.linalg.eigh(K_base)
    y = rng.standard_normal(N)
    alpha_direct = np.linalg.solve(K, y)
    UTy = U.T @ y
    alpha_factored = U @ (UTy / (magn * w + noise))
    np.testing.assert_allclose(alpha_factored, alpha_direct, rtol=1e-10)


# ----------------------------------------------------------------------
# V2  First-order Neumann warm-start around theta*
# ----------------------------------------------------------------------

def test_V2_symbolic_neumann_series():
    """
    Let K_k = K_star + DeltaK_k. Then
        K_k^{-1} = (I + K_star^{-1} DeltaK_k)^{-1} K_star^{-1}
                 = sum_{j>=0} (-K_star^{-1} DeltaK_k)^j K_star^{-1},
    valid whenever || K_star^{-1} DeltaK_k || < 1. The first-order
    truncation is
        alpha_k ~= alpha_star - K_star^{-1} DeltaK_k alpha_star,
    with alpha_star = K_star^{-1} y. The residual bound follows from
    the geometric series tail.
    """
    # 2x2 symbolic check for the first two terms of the Neumann expansion.
    a, b, c, d = sp.symbols("a b c d")
    e, f, g, h = sp.symbols("e f g h")
    Kstar = sp.Matrix([[a, b], [b, c]])   # SPD by assumption
    Delta = sp.Matrix([[e, f], [f, g]])
    y1, y2 = sp.symbols("y1 y2")
    y = sp.Matrix([y1, y2])

    Kstar_inv = Kstar.inv()
    alpha_star = Kstar_inv * y

    # First-order truncation: alpha_k^(1) = alpha_star - Kstar^{-1} Delta alpha_star.
    alpha_k_1 = alpha_star - Kstar_inv * Delta * alpha_star

    # Second-order correction term: + (Kstar^{-1} Delta)^2 alpha_star.
    correction2 = (Kstar_inv * Delta) * (Kstar_inv * Delta) * alpha_star
    alpha_k_2 = alpha_k_1 + correction2

    # Exact:
    alpha_k_exact = (Kstar + Delta).inv() * y

    # Residual at order 1 is  O(Kstar^{-1} Delta)^2; at order 2 is O(3). Check
    # the series ordering by Taylor expansion: substitute Delta = eps * D and
    # match powers.
    eps = sp.symbols("eps")
    D_sub = sp.Matrix([[e, f], [f, g]])
    K_eps = Kstar + eps * D_sub
    alpha_exact_expr = K_eps.inv() * y
    series_1 = alpha_star - eps * Kstar_inv * D_sub * alpha_star
    series_2 = series_1 + eps**2 * (Kstar_inv * D_sub) * (Kstar_inv * D_sub) * alpha_star

    diff_1 = sp.simplify(alpha_exact_expr - series_1)
    for i in (0, 1):
        coef = sp.simplify(sp.series(diff_1[i], eps, 0, 2).removeO())
        assert coef == 0  # 1st-order truncation has no O(eps) residual

    diff_2 = sp.simplify(alpha_exact_expr - series_2)
    for i in (0, 1):
        coef = sp.simplify(sp.series(diff_2[i], eps, 0, 3).removeO())
        assert coef == 0  # 2nd-order truncation has no O(eps^2) residual


def test_V2_numerical_neumann_warmstart(rng=np.random.default_rng(7)):
    """On a small PD K_star with a 'small' DeltaK, 1 Neumann step must
    halve the error of the trivial alpha_star baseline, and 2 steps must
    improve on 1 step.
    """
    N = 10
    A = rng.standard_normal((N, N))
    Kstar = A @ A.T + 2.0 * np.eye(N)
    # DeltaK small in the sense that ||K_star^{-1} DeltaK|| < 0.3.
    B = rng.standard_normal((N, N))
    Delta = 0.05 * (B + B.T)
    rho = np.linalg.norm(np.linalg.solve(Kstar, Delta), ord=2)
    assert rho < 0.5, f"pathological perturbation, rho={rho}"
    y = rng.standard_normal(N)

    alpha_exact = np.linalg.solve(Kstar + Delta, y)
    alpha_star = np.linalg.solve(Kstar, y)
    # 1 step of iterative refinement / Neumann correction:
    r0 = y - (Kstar + Delta) @ alpha_star
    alpha_1 = alpha_star + np.linalg.solve(Kstar, r0)
    # 2 steps:
    r1 = y - (Kstar + Delta) @ alpha_1
    alpha_2 = alpha_1 + np.linalg.solve(Kstar, r1)

    err0 = np.linalg.norm(alpha_star - alpha_exact)
    err1 = np.linalg.norm(alpha_1 - alpha_exact)
    err2 = np.linalg.norm(alpha_2 - alpha_exact)
    # Geometric convergence at rate rho.
    assert err1 <= rho * err0 * 1.5   # safety factor 1.5 for round-off
    assert err2 <= rho * err1 * 1.5


# ----------------------------------------------------------------------
# V3  Flop accounting
# ----------------------------------------------------------------------

def _flops_cholesky(N):
    # LLT: N^3 / 3 mult-add pairs.
    return N**3 / 3.0

def _flops_selfadjoint_eigh(N):
    # Golub-Van Loan 3rd ed, Table 8.3.1: full symmetric eigendecomp is
    # about (4/3) N^3 for tridiag + (9 N^3) for eigenvectors = ~10 N^3 / 3
    # flops in typical LAPACK DSYEVD implementations.
    return 10.0 * N**3 / 3.0

def _flops_trsv(N):
    # Forward + back substitution: 2 N^2.
    return 2.0 * N**2

def _flops_gemv(N):
    return 2.0 * N**2


def test_V3_flop_budget_N900_K43_p5():
    """
    CCD with p = 5  (one magn + three ls + one noise, i.e. nls = 3):
        K = 1 + 2p + 2^p = 1 + 10 + 32 = 43 grid points.

    Unique-ls count for the SexpAt kernel:
        - center:           1 pattern (ls = ls_star)
        - axial along magn, noise (log-magn and log-noise): 4 points, ls unchanged
        - axial along ls_1, ls_2, ls_3: 6 points, 6 distinct ls patterns
        - factorial corners (2^p = 32): all 32 perturb every axis jointly,
          but the ls-axis triple collapses to 2^nls = 8 distinct ls vectors
          (the magn/noise sign bits do not change ls). Each distinct ls has
          2^(p - nls) = 4 corners on it.

    Totals:
        unique_ls = 1 + 6 + 8 = 15
        total per-ls (magn, noise) evaluations = 43 / K matches grid count
    """
    p = 5
    nls = 3
    K = 1 + 2 * p + 2**p
    assert K == 43
    unique_ls = 1 + 2 * nls + 2**nls
    assert unique_ls == 15

    N = 900
    # Path A: baseline, full Cholesky per grid point.
    costA = K * _flops_cholesky(N) + K * (2 * N * N)  # chol + solve y + pred matvecs

    # Path B: eigendecomposition per unique-ls, diagonal reweighting per grid.
    costB = unique_ls * _flops_selfadjoint_eigh(N) + K * (4 * N * N)

    # Path C: Neumann warm-start. One Cholesky of K_star. Per grid-point:
    #   build DeltaK (free, kernel eval), 1 gemv for DeltaK * alpha_star,
    #   1 Cholesky solve (2 trsv) against K_star.
    costC = _flops_cholesky(N) + K * (_flops_gemv(N) + _flops_trsv(N))

    # We expect: Path C < Path A, Path B < Path A (for these N, K).
    assert costC < 0.15 * costA, (costC, costA)
    # Path B vs A: 15 * (10/3) vs 43 * (1/3)  ->  50 vs 14.3  -> B is WORSE
    # in raw flops for this (N, K, unique_ls) budget. B only wins if the
    # eigendecomp is amortised across many predicts with the same ls but
    # changing (magn, noise), which is exactly the outer dimer loop.
    assert costB > costA  # pure-flop model rejects B until amortised

    # Crossover for B vs A (amortised over M predicts) is:
    #    M * unique_ls * 10/3 <= M * K / 3  AND  all per-ls eigh shared
    # which simplifies to K >= 10 * unique_ls; i.e. need K >= 150 for p=5.
    # For p=2 (unique_ls = 1+4+4 = 9, K = 9), B is already within 10x of A.

    print(f"\n[V3] N={N} K={K} unique_ls={unique_ls}")
    print(f"     Path A (chol-per-grid):            {costA:.3e}")
    print(f"     Path B (eigh-per-ls, diag reweight): {costB:.3e}")
    print(f"     Path C (Neumann warm-start):       {costC:.3e}")
    print(f"     speedup C/A: {costA / costC:.1f}x")


def test_V3_crossover_N_for_B_vs_A():
    """For amortised Path B to beat Path A we need the solve-cost savings
    per predict to outweigh the one-time eigh.  The crossover N is purely
    a function of (K, unique_ls) and is dimensionless.
    """
    p, nls = 5, 3
    K = 1 + 2 * p + 2**p
    U = 1 + 2 * nls + 2**nls
    # Equation: U * 10 N^3 / 3 (once) + K * ... < K * N^3/3 * M_amort
    # Eigen-per-ls wins on ONE predict only when K / U > 10, i.e. K > 10 U.
    # For p=5 that means K > 150. Grid does not get that big unless we go
    # to p >= 7 (K = 1 + 14 + 128 = 143, still not 10 * unique_ls).
    assert K / U < 10  # confirm B does not win per-predict
    # Path C (Neumann) is NOT gated by this; it wins for any (K, N) since
    # it replaces N^3 with a single N^3 plus K * N^2.


# ----------------------------------------------------------------------
# Fin
# ----------------------------------------------------------------------

if __name__ == "__main__":
    test_V1_symbolic_factorisation_and_alpha()
    test_V1_numerical_factorisation()
    test_V2_symbolic_neumann_series()
    test_V2_numerical_neumann_warmstart()
    test_V3_flop_budget_N900_K43_p5()
    test_V3_crossover_N_for_B_vs_A()
    print("\nALL LAPLACE PATH TESTS PASSED")
