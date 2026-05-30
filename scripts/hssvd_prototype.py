#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
#
# HS-SVD stable-basis PROTOTYPE for the Gaussian / squared-exponential kernel,
# validated numerically before the C++ port: proves cond(working matrix) drops
# from ~1e16 (direct Phi Lambda Phi^T) to O(1) (stable basis Psi) WHILE giving
# the SAME interpolant -- the fundamental conditioning fix that the nugget can
# only floor at 1/eps.
#
# References (DOIs verified via ookcite):
#   Fasshauer & McCourt, SIAM J. Sci. Comput. 34(2):A737-A762, 2012.
#     doi:10.1137/110824784   (HS-SVD; the eigenfunctions + the Psi construction)
#   Fornberg, Larsson & Flyer, SIAM J. Sci. Comput. 33(2):869-892, 2011.
#     doi:10.1137/09076756X   (RBF-QR precursor)
#   Fasshauer & McCourt, "Kernel-based Approximation Methods using MATLAB",
#     World Scientific, 2015.  doi:10.1142/9335
#
# 1D first (the validatable core). The d-dimensional separable SE kernel uses
# tensor-product eigenfunctions with a graded multi-index truncation; the 1D
# case proves the algorithm + the cond collapse, which is the gating result.

import math

import numpy as np

np.set_printoptions(precision=3, suppress=False, linewidth=120)


def gauss_eigs(x, n_max, eps, alpha):
    """Fasshauer-McCourt Gaussian-kernel Mercer eigenfunctions phi_n(x) and
    eigenvalues lambda_n for K(x,z)=exp(-eps^2 (x-z)^2), weight
    rho(x)=alpha/sqrt(pi) exp(-alpha^2 x^2). Verified symbolically in
    derive_hssvd_gradient.py."""
    beta = (1.0 + (2.0 * eps / alpha) ** 2) ** 0.25
    delta2 = alpha**2 / 2.0 * (beta**2 - 1.0)
    denom = alpha**2 + delta2 + eps**2
    n = np.arange(n_max)
    lam = np.sqrt(alpha**2 / denom) * (eps**2 / denom) ** n  # (n_max,)
    # phi_n(x) = sqrt(beta/(2^n n!)) exp(-delta2 x^2) H_n(alpha beta x)
    from numpy.polynomial.hermite import hermval
    u = alpha * beta * np.asarray(x)
    Phi = np.empty((len(x), n_max))
    for k in range(n_max):
        c = np.zeros(k + 1); c[k] = 1.0
        gamma = np.sqrt(beta / (2.0**k * math.factorial(k)))
        Phi[:, k] = gamma * np.exp(-delta2 * np.asarray(x) ** 2) * hermval(u, c)
    return Phi, lam, dict(beta=beta, delta2=delta2)


def direct_K(x, eps):
    d = np.subtract.outer(x, x)
    return np.exp(-(eps**2) * d**2)


def hssvd_factor(Xtrain, eps, alpha, n_extra=20):
    """Build the HS-SVD stable interpolation matrix Psi_X (M x M) and the data
    needed to evaluate the stable basis at new points. N = M + n_extra
    eigenfunctions (FM: N slightly > M)."""
    M = len(Xtrain)
    N = M + n_extra
    Phi, lam, aux = gauss_eigs(Xtrain, N, eps, alpha)        # (M, N)
    Phi1, Phi2 = Phi[:, :M], Phi[:, M:]                       # (M,M),(M,N-M)
    lam1, lam2 = lam[:M], lam[M:]
    # Correction C = Lambda_2 Phi_2^T Phi_1^{-T} Lambda_1^{-1}, ((N-M) x M).
    # Stable: the only ratios are lam2/lam1 < 1 (decaying eigenvalues), never
    # the tiny lam themselves.
    Phi1_invT = np.linalg.inv(Phi1).T                        # Phi_1^{-T}
    C = (lam2[:, None] * (Phi2.T @ Phi1_invT)) / lam1[None, :]   # (N-M, M)
    Psi_X = Phi1 + Phi2 @ C                                   # (M, M)
    return dict(Psi_X=Psi_X, C=C, M=M, N=N, eps=eps, alpha=alpha)


def hssvd_eval_basis(fac, Xtest):
    Phi, _, _ = gauss_eigs(Xtest, fac["N"], fac["eps"], fac["alpha"])
    Phi1, Phi2 = Phi[:, : fac["M"]], Phi[:, fac["M"] :]
    return Phi1 + Phi2 @ fac["C"]                             # Psi(Xtest), (m, M)


def main():
    rng = np.random.default_rng(0)
    M = 40
    Xtrain = np.sort(rng.uniform(-3, 3, M))
    eps, alpha = 0.5, 1.0  # small shape (flat) -> direct K catastrophically ill-cond
    ytrain = np.sin(2.0 * Xtrain) * np.exp(-0.1 * Xtrain**2)

    # --- direct (ill-conditioned) ---
    K = direct_K(Xtrain, eps)
    cK = np.linalg.cond(K)
    cD = np.linalg.solve(K, ytrain)

    # --- HS-SVD stable basis ---
    fac = hssvd_factor(Xtrain, eps, alpha)
    cPsi = np.linalg.cond(fac["Psi_X"])
    b = np.linalg.solve(fac["Psi_X"], ytrain)

    # --- same interpolant? compare predictions on a test grid ---
    Xt = np.linspace(-3, 3, 200)
    Kt = np.exp(-(eps**2) * np.subtract.outer(Xt, Xtrain) ** 2)
    s_direct = Kt @ cD
    s_hssvd = hssvd_eval_basis(fac, Xt) @ b
    max_pred_diff = np.max(np.abs(s_direct - s_hssvd))
    rmse_train = np.sqrt(np.mean((hssvd_eval_basis(fac, Xtrain) @ b - ytrain) ** 2))

    print(f"cond(K_direct)   = {cK:.3e}")
    print(f"cond(Psi_X)      = {cPsi:.3e}   (HS-SVD stable basis)")
    print(f"cond improvement = {cK / cPsi:.3e}x")
    print(f"max|s_direct - s_hssvd| on test grid = {max_pred_diff:.3e}  (same interpolant)")
    print(f"HS-SVD train RMSE = {rmse_train:.3e}  (interpolation)")
    ok = (cPsi < cK / 1e3) and (max_pred_diff < 1e-6) and (rmse_train < 1e-8)
    print(f"\nHSSVD_PROTOTYPE_PASS={ok}")


if __name__ == "__main__":
    main()
