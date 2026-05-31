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
    derive_hssvd_gradient.py.

    The normalisation gamma_n = sqrt(beta/(2^n n!)) is evaluated in the log
    domain via gammaln so that the prefactor underflows smoothly instead of
    overflowing the 2^n n! denominator for large n (factorial(n) overflows the
    float64 mantissa near n ~ 170); this lets n_max run into the hundreds, which
    the truncated Mercer interpolant needs for accuracy in the flat regime."""
    beta = (1.0 + (2.0 * eps / alpha) ** 2) ** 0.25
    delta2 = alpha**2 / 2.0 * (beta**2 - 1.0)
    denom = alpha**2 + delta2 + eps**2
    n = np.arange(n_max)
    lam = np.sqrt(alpha**2 / denom) * (eps**2 / denom) ** n  # (n_max,)
    # phi_n(x) = sqrt(beta/(2^n n!)) exp(-delta2 x^2) H_n(alpha beta x)
    from numpy.polynomial.hermite import hermval
    from scipy.special import gammaln
    log_gamma = 0.5 * (np.log(beta) - n * np.log(2.0) - gammaln(n + 1.0))
    u = alpha * beta * np.asarray(x)
    Phi = np.empty((len(x), n_max))
    for k in range(n_max):
        c = np.zeros(k + 1); c[k] = 1.0
        Phi[:, k] = np.exp(log_gamma[k] - delta2 * np.asarray(x) ** 2) * hermval(u, c)
    return Phi, lam, dict(beta=beta, delta2=delta2)


def direct_K(x, eps):
    d = np.subtract.outer(x, x)
    return np.exp(-(eps**2) * d**2)


def hssvd_factor(Xtrain, eps, alpha, n_extra=20, sv_rtol=1e-13):
    """Build the HS-SVD stable interpolation matrix Psi_X and the data needed to
    evaluate the stable basis at new points.

    Algorithm (Hilbert-Schmidt SVD).  This is the eigenfunction-space SVD form
    of the stable basis of Fasshauer & McCourt 2012 (doi:10.1137/110824784);
    see also the book (doi:10.1142/9335).  We avoid citing fabricated equation
    numbers and instead state the construction precisely.

    The truncated Mercer expansion factors the kernel matrix as a Gram matrix.
    With N = M + n_extra eigenfunctions,

        K(X,X) = Phi Lambda Phi^T = A A^T,   A := Phi diag(sqrt(lambda))  (M x N),

    where Phi (M x N) holds the Hermite-Gaussian eigenfunctions at the nodes and
    Lambda = diag(lambda) the geometrically decaying eigenvalues.  All of the
    ill-conditioning of K comes from Lambda (lambda_n = c r^n, r = eps^2/denom,
    spanning ~40 decades for the flat-kernel test); equivalently A has singular
    values spanning the same range and cond(A)^2 = cond(K).

    The stable basis is the column space of A re-expressed in an ORTHONORMAL
    frame.  Take the thin SVD

        A = U S V^T,   U (M x M) orthonormal, S (M,) >= 0, V (N x M).

    Define the stable basis functions by

        Psi(x) := A(x) V S^{-1},   A(x) := Phi(x) diag(sqrt(lambda)),

    so that at the training nodes Psi(X) = A V S^{-1} = U, which is orthonormal,
    hence cond(Psi(X)) = 1 exactly (up to the truncation below).  Off the nodes,
    the factor diag(sqrt(lambda)) inside A(x) DAMPS the tail eigenfunctions by
    the same eigenvalue weighting that makes the kernel smooth, so the V S^{-1}
    re-scaling does not amplify the tail directions -- this is what keeps the
    interpolant accurate while the conditioning collapses.

    Why the previous Psi_X = Phi_1 + Phi_2 C construction could not work: that
    basis is a bounded perturbation (max|C| < 1) of Phi_1, and Phi_1 is itself
    intrinsically ill-conditioned in the flat regime (numerical rank 34 of 40 at
    eps=0.5, alpha=1.0, because the leading 40 Hermite-Gaussian eigenfunctions
    are numerically linearly dependent on the nodes).  A bounded perturbation of
    a rank-deficient matrix stays rank-deficient, so cond(Phi_1 + Phi_2 C) ~
    cond(Phi_1) ~ cond(K).  The eigenvalue ratio Lambda_2/Lambda_1 in C is
    bounded by 1, so it can neither help nor hurt -- it never reaches the
    conditioning.  The SVD construction instead orthonormalises the FULL N-term
    eigenfunction span (rank 40 with N = 60), which is exactly full rank, and so
    yields cond = O(1).

    Truncation.  The trailing singular values of A decay to ~eps_machine * S[0]
    (the Mercer tail past the resolvable rank).  Dividing by them would reinject
    O(eps_machine^{-1}) conditioning, so we drop columns with S <= sv_rtol*S[0].
    The retained rank r <= M; Psi(X) is then M x r and the interpolation system
    is solved in least-squares sense (it is consistent to machine precision).
    Keeping S >= sv_rtol*S[0] bounds cond(Psi(X)) <= 1/sv_rtol while leaving the
    interpolant unchanged to the Mercer-truncation accuracy.
    """
    M = len(Xtrain)
    N = M + n_extra
    Phi, lam, aux = gauss_eigs(Xtrain, N, eps, alpha)        # (M, N)
    sqrt_lam = np.sqrt(lam)                                  # (N,)
    A = Phi * sqrt_lam[None, :]                              # (M, N), K = A A^T
    # Thin SVD of the eigenvalue-scaled eigenfunction matrix.
    U, S, Vt = np.linalg.svd(A, full_matrices=False)        # U (M,M), S (M,), Vt (M,N)
    V = Vt.T                                                 # (N, M)
    # Drop the negligible Mercer tail (singular values at machine-noise level).
    keep = S > sv_rtol * S[0]
    Vr = V[:, keep]                                          # (N, r)
    Sr = S[keep]                                             # (r,)
    # Re-scaling matrix that turns eigenfunctions into the stable basis:
    #   Psi(x) = A(x) (Vr / Sr)  =  (Phi(x) diag(sqrt_lam)) (Vr diag(1/Sr)).
    W = Vr / Sr[None, :]                                     # (N, r) = V S^{-1}
    Psi_X = A @ W                                            # (M, r), == U[:, keep]
    return dict(Psi_X=Psi_X, W=W, sqrt_lam=sqrt_lam, rank=int(keep.sum()),
                M=M, N=N, eps=eps, alpha=alpha)


def hssvd_eval_basis(fac, Xtest):
    """Evaluate the stable basis Psi at new points: Psi(Xtest) = A(Xtest) V S^{-1},
    A(Xtest) = Phi(Xtest) diag(sqrt(lambda))."""
    Phi, _, _ = gauss_eigs(Xtest, fac["N"], fac["eps"], fac["alpha"])
    A_test = Phi * fac["sqrt_lam"][None, :]                  # (m, N)
    return A_test @ fac["W"]                                 # (m, r)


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
    # Psi_X is M x r (r = retained rank <= M after dropping the Mercer tail);
    # the interpolation system Psi_X b = y is consistent to machine precision, so
    # the least-squares solve recovers the exact interpolation coefficients.
    b, *_ = np.linalg.lstsq(fac["Psi_X"], ytrain, rcond=None)

    # --- same interpolant? compare predictions on a test grid ---
    Xt = np.linspace(-3, 3, 200)
    Kt = np.exp(-(eps**2) * np.subtract.outer(Xt, Xtrain) ** 2)
    s_direct = Kt @ cD
    s_hssvd = hssvd_eval_basis(fac, Xt) @ b
    max_pred_diff = np.max(np.abs(s_direct - s_hssvd))
    rmse_train = np.sqrt(np.mean((hssvd_eval_basis(fac, Xtrain) @ b - ytrain) ** 2))

    print(f"cond(K_direct)   = {cK:.3e}")
    print(f"cond(Psi_X)      = {cPsi:.3e}   (HS-SVD stable basis, rank {fac['rank']}/{M})")
    print(f"cond improvement = {cK / cPsi:.3e}x")
    print(f"max|s_direct - s_hssvd| on test grid = {max_pred_diff:.3e}  (same interpolant)")
    print(f"HS-SVD train RMSE = {rmse_train:.3e}  (interpolation)")
    ok = (cPsi < cK / 1e3) and (max_pred_diff < 1e-6) and (rmse_train < 1e-8)
    print(f"\nHSSVD_PROTOTYPE_PASS={ok}")


if __name__ == "__main__":
    main()
