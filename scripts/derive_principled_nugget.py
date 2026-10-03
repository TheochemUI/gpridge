#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13", "numpy>=1.26"]
# ///
"""Symbolic + numeric derivation of the Marchildon-Zingg principled nugget.

Backs gpr/ml/gp/Helpers.h (computePrincipledNugget / applyPrincipledDiagonalNugget).

Marchildon & Zingg, arXiv:2307.05855 (GpGradPy): bound the condition number of
the (gradient-enhanced) kernel by a DATA-DRIVEN nugget with no tuned scale.

Setup. Let K be the SPD kernel Gram. The symmetric Jacobi preconditioner
P = sqrt(diag(K)) turns K into the unit-diagonal correlation matrix
    K_tilde = P^{-1} K P^{-1},   diag(K_tilde) = 1.
For the gradient-enhanced kernel the matrix dimension is N = n_x (d+1)
(n_x sample points, value + d gradient rows each); gradient-free N = n_x.

Claim (bound). With eta = N / (kappa_max - 1),
    cond(K_tilde + eta I) <= kappa_max.

Proof.
  K_tilde is SPD with unit diagonal, so trace(K_tilde) = N and, since every
  eigenvalue is >= 0, lambda_max(K_tilde) <= sum of eigenvalues = N. Also
  lambda_min(K_tilde) >= 0. Adding eta I shifts the spectrum by eta:
    lambda_max(K_tilde + eta I) <= N + eta,
    lambda_min(K_tilde + eta I) >= eta > 0,
  hence cond = lambda_max/lambda_min <= (N + eta)/eta = 1 + N/eta. Substituting
  eta = N/(kappa_max - 1) gives 1 + (kappa_max - 1) = kappa_max.            QED

The production solve folds P back onto K:  K_tilde + eta I = P^{-1}(K + eta P^2)P^{-1}
with P^2 = diag(K), i.e. K(i,i) += eta*K(i,i). Cholesky is invariant under
symmetric diagonal scaling (van der Sluis 1969), so the folded factor inherits
the kappa_max-bounded backward stability and the P factors cancel in the mean
weight alpha = (K + eta diag(K))^{-1} y.

Run:  pixi run -e symbolic python scripts/derive_principled_nugget.py
"""

from __future__ import annotations

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import numpy as np
import sympy as sp


# --- symbolic core ---------------------------------------------------------


def check_symbolic_bound() -> None:
    N, kappa_max, eta = sp.symbols("N kappa_max eta", positive=True)

    # cond bound from the spectral argument: (lambda_max + eta)/(lambda_min + eta)
    # with lambda_max <= N (unit-diag PSD trace) and lambda_min >= 0 -> worst
    # case lambda_min = 0:  cond <= (N + eta)/eta.
    cond_bound = (N + eta) / eta
    assert sp.simplify(cond_bound - (1 + N / eta)) == 0
    print("  [n1] cond <= (N+eta)/eta = 1 + N/eta  (symbolic):          PASS")

    # Solve cond_bound == kappa_max for the nugget.
    sol = sp.solve(sp.Eq(cond_bound, kappa_max), eta)
    assert sol == [N / (kappa_max - 1)], f"eta solve = {sol}"
    print("  [n2] solve (N+eta)/eta = kappa_max  ->  eta = N/(kmax-1):  PASS")

    # Back-substitute: the bound collapses to exactly kappa_max.
    eta_star = N / (kappa_max - 1)
    collapsed = sp.simplify(cond_bound.subs(eta, eta_star))
    assert collapsed == kappa_max, f"collapsed bound = {collapsed}"
    print("  [n3] cond_bound.subs(eta*) simplifies to kappa_max:        PASS")

    # Gradient-enhanced dimension N = n_x (d+1); gradient-free N = n_x.
    n_x, d = sp.symbols("n_x d", positive=True)
    eta_ge = eta_star.subs(N, n_x * (d + 1))
    eta_gf = eta_star.subs(N, n_x)
    # eta linear in n_x (slope (d+1)/(kmax-1)) and in (d+1).
    assert sp.simplify(sp.diff(eta_ge, n_x) - (d + 1) / (kappa_max - 1)) == 0
    assert sp.simplify(sp.diff(eta_ge, d) - n_x / (kappa_max - 1)) == 0
    assert sp.simplify(eta_gf - n_x / (kappa_max - 1)) == 0
    print("  [n4] eta = n_x(d+1)/(kmax-1) linear in n_x and (d+1):      PASS")


# --- numeric verification on an ill-conditioned SE Gram --------------------


def se_gram(X: np.ndarray, ell: float = 1.0, sf2: float = 1.0) -> np.ndarray:
    """Squared-exponential value Gram (SPD)."""
    sq = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)
    return sf2 * np.exp(-0.5 * sq / (ell * ell))


def symmetric_jacobi(K: np.ndarray):
    """K_tilde = P^{-1} K P^{-1} with P = sqrt(diag(K)); returns (K_tilde, P)."""
    P = np.sqrt(np.diag(K))
    inv = 1.0 / P
    return (inv[:, None] * K) * inv[None, :], P


def computed_nugget(
    n_x: int, d: int, kappa_max: float, gradient_enhanced: bool = True
) -> float:
    """Mirror of detail::computePrincipledNugget."""
    if not (kappa_max > 1.0) or n_x <= 0:
        return 0.0
    N = n_x * (d + 1) if gradient_enhanced else n_x
    return N / (kappa_max - 1.0)


def check_numeric_bound() -> None:
    rng = np.random.default_rng(7)
    n_x, d = 12, 2
    X = rng.standard_normal((n_x, d))
    X[1] = X[0] + 1e-5  # near-duplicate row -> cond(K) ~ 1/gap^2 enormous

    # Value-only Gram: dimension N = n_x (gradient-free path).
    K = se_gram(X)
    K_tilde, _ = symmetric_jacobi(K)

    # Unit diagonal and trace == N are the structural facts the proof uses.
    N = K_tilde.shape[0]
    assert np.allclose(np.diag(K_tilde), 1.0, atol=1e-12)
    assert abs(np.trace(K_tilde) - N) < 1e-9
    print(f"  [n5] K_tilde unit-diagonal, trace == N == {N}:             PASS")

    cond_raw = np.linalg.cond(K_tilde)
    print(f"       (unregularized cond(K_tilde) = {cond_raw:.3e})")

    kappa_max = 1.0 / np.sqrt(np.finfo(np.float64).eps)  # ~ 6.7e7 default
    eta = computed_nugget(n_x, d, kappa_max, gradient_enhanced=False)
    assert abs(eta - N / (kappa_max - 1.0)) < 1e-30

    Kr = K_tilde + eta * np.eye(N)
    cond_reg = np.linalg.cond(Kr)
    assert cond_reg <= kappa_max * (1 + 1e-9), (
        f"cond {cond_reg:.6e} exceeds kappa_max {kappa_max:.6e}"
    )
    print(
        f"  [n6] cond(K_tilde+eta I) = {cond_reg:.4e} <= kappa_max "
        f"{kappa_max:.4e}:  PASS"
    )

    # The folded production form K(i,i) += eta*K(i,i) yields, after symmetric
    # Jacobi preconditioning, exactly K_tilde + eta I (van der Sluis identity).
    K_folded = K.copy()
    for i in range(N):
        K_folded[i, i] += eta * K_folded[i, i]
    K_folded_tilde, _ = symmetric_jacobi(K_folded)
    assert np.allclose(K_folded_tilde, Kr, atol=1e-10)
    print("  [n7] folded K(i,i)+=eta*K(i,i) precond == K_tilde+eta I:   PASS")

    # eta scales linearly: double n_x -> double eta; (d+1)->2(d+1) -> double eta.
    e0 = computed_nugget(10, 3, kappa_max, True)
    e_nx = computed_nugget(20, 3, kappa_max, True)
    e_d = computed_nugget(10, 7, kappa_max, True)  # (d+1): 4 -> 8
    assert abs(e_nx / e0 - 2.0) < 1e-9
    assert abs(e_d / e0 - 2.0) < 1e-9
    print("  [n8] eta doubles when n_x doubles and when (d+1) doubles:  PASS")

    # Sweep kappa_max targets: the realized bound never exceeds the target.
    for km in (1e2, 1e4, 1e6, kappa_max):
        e = computed_nugget(n_x, d, km, gradient_enhanced=False)
        c = np.linalg.cond(K_tilde + e * np.eye(N))
        assert c <= km * (1 + 1e-9), f"km={km}: cond {c} > {km}"
    print("  [n9] realized cond <= kappa_max across target sweep:       PASS")


def main() -> None:
    print("symbolic condition-number bound")
    check_symbolic_bound()
    print("numeric verification (ill-conditioned SE Gram, near-duplicate row)")
    check_numeric_bound()
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
