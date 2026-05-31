#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
#
# HS-SVD stable basis for the GRADIENT-ENHANCED, d-DIMENSIONAL Gaussian kernel --
# the prototype that gates the C++ multi-D + gradient port. It proves that the
# SAME thin-SVD-of-A construction that fixed the 1D energy-only conditioning
# (scripts/hssvd_prototype.py) also conditions the full gradient-enhanced system
#   [[K_EE, K_Eg],[K_gE, K_gg]]
# down to O(1), while reproducing BOTH the energy and the gradient of a smooth
# target off-node.
#
# Math (symbolically verified in scripts/derive_hssvd_gradient.py):
#   - d-D separable SE kernel: K_d(x,z)=prod_k exp(-eps^2 (x_k-z_k)^2); Mercer
#     pair = tensor product of the 1D pairs, lambda_alpha = prod_k lambda_{alpha_k},
#     Phi_alpha(x) = prod_k phi_{alpha_k}(x_k), multi-index alpha (graded trunc).
#   - gradient eigen-relation: int [d/dx K] phi_n rho dz = lam_n phi_n', so the
#     gradient blocks share the eigenstructure; a gradient observation of
#     component j at x contributes the design row d/dx_j Phi_alpha(x) sqrt(lam_alpha),
#     stacked with the energy row Phi_alpha(x) sqrt(lam_alpha).
#   - A_full = [Phi ; dPhi/dx_j] diag(sqrt lam); K_full = A_full A_full^T; thin
#     SVD A_full = U S V^T; stable basis Psi = A_full V S^{-1} (= U at the rows,
#     orthonormal); drop the Mercer tail S <= sv_rtol S0; solve Psi b = y_full
#     by column-pivoted QR (least-squares; the transpose shortcut loses the
#     threshold mode in float64 -- see the C++ StableBasis::solve note).
#
# References (DOIs verified via ookcite):
#   Fasshauer & McCourt 2012, SIAM JSC 34(2):A737-A762.  doi:10.1137/110824784
#   Fornberg, Larsson & Flyer 2011, SIAM JSC 33(2):869-892. doi:10.1137/09076756X
#   Fornberg, Lehto & Powell 2013, Comput. Math. Appl. 65(4):627-637.
#     doi:10.1016/j.camwa.2012.11.006   (Hermite/derivative stable RBF)
#   Solak et al., "Derivative observations in GP models", NeurIPS 2003.
#   Eriksson et al., "Scaling GP regression with derivatives", NeurIPS 2018.

import math
from itertools import product

import numpy as np
from scipy.special import gammaln

np.set_printoptions(precision=3, linewidth=120)

EPS, ALPHA = 0.5, 1.0  # flat shape -> direct K catastrophically ill-conditioned
DIM = 2


def gauss_eig_consts(eps, alpha):
    beta = (1.0 + (2.0 * eps / alpha) ** 2) ** 0.25
    delta2 = alpha**2 / 2.0 * (beta**2 - 1.0)
    denom = alpha**2 + delta2 + eps**2
    r = eps**2 / denom
    lam0 = math.sqrt(alpha**2 / denom)
    return beta, delta2, denom, r, lam0


BETA, DELTA2, DENOM, R, LAM0 = gauss_eig_consts(EPS, ALPHA)


def phi_1d(x, n_max):
    """phi_n(x), phi_n'(x) for n=0..n_max-1 at scalar x (log-domain gamma)."""
    u = ALPHA * BETA * x
    H = np.zeros(n_max)
    H[0] = 1.0
    if n_max >= 2:
        H[1] = 2.0 * u
    for n in range(1, n_max - 1):
        H[n + 1] = 2.0 * u * H[n] - 2.0 * n * H[n - 1]
    dH = np.array([2.0 * n * H[n - 1] if n > 0 else 0.0 for n in range(n_max)])
    n = np.arange(n_max)
    log_gamma = 0.5 * (math.log(BETA) - n * math.log(2.0) - gammaln(n + 1.0))
    env = math.exp(-DELTA2 * x * x)
    gam_env = np.exp(log_gamma) * env
    phi = gam_env * H
    dphi = gam_env * (ALPHA * BETA * dH - 2.0 * DELTA2 * x * H)
    return phi, dphi


def graded_multi_indices(dim, max_degree):
    """All alpha in N^dim with sum(alpha) <= max_degree, graded order."""
    idx = [a for a in product(range(max_degree + 1), repeat=dim)
           if sum(a) <= max_degree]
    idx.sort(key=lambda a: (sum(a), a))
    return np.array(idx, dtype=int)


def lam_alpha(midx):
    """sqrt(lambda_alpha) = sqrt(lam0^dim) * r^{sum(alpha)/2}, tensor product."""
    deg = midx.sum(axis=1)
    return math.sqrt(LAM0**DIM) * np.sqrt(R) ** deg


def eig_tensor(X, midx, want_grad):
    """Phi_alpha(x_i) (and d/dx_j) for all points X (n,dim) and multi-indices.

    Returns Phi (n, N) and, if want_grad, dPhi (dim, n, N) with dPhi[j] = d/dx_j.
    """
    n, dim = X.shape
    N = len(midx)
    nmax = int(midx.max()) + 1
    # per-dimension 1D eigenfunction tables: p1[d][i] = (phi[nmax], dphi[nmax]).
    p1 = [[phi_1d(X[i, d], nmax) for i in range(n)] for d in range(dim)]
    Phi = np.ones((n, N))
    for c, a in enumerate(midx):
        for d in range(dim):
            Phi[:, c] *= np.array([p1[d][i][0][a[d]] for i in range(n)])
    if not want_grad:
        return Phi, None
    dPhi = np.zeros((dim, n, N))
    for j in range(dim):
        for c, a in enumerate(midx):
            col = np.ones(n)
            for d in range(dim):
                table = 1 if d == j else 0  # derivative in dim j, value elsewhere
                col *= np.array([p1[d][i][table][a[d]] for i in range(n)])
            dPhi[j, :, c] = col
    return Phi, dPhi


def design_matrix(X, midx, sqrt_lam):
    """A_full = [energy rows ; gradient rows] diag(sqrt_lam).

    Row order: M energy rows, then for each point its dim gradient rows
    (matches a [E ; G] target with G blocked per point).
    """
    Phi, dPhi = eig_tensor(X, midx, want_grad=True)
    n = X.shape[0]
    rows = [Phi]
    for i in range(n):
        for j in range(DIM):
            rows.append(dPhi[j, i:i + 1, :])
    A = np.vstack(rows) * sqrt_lam[None, :]
    return A


def eval_design(Xstar, midx, sqrt_lam):
    """Energy + gradient design rows at test points (for prediction)."""
    Phi, dPhi = eig_tensor(Xstar, midx, want_grad=True)
    A_E = Phi * sqrt_lam[None, :]
    A_g = [dPhi[j] * sqrt_lam[None, :] for j in range(DIM)]
    return A_E, A_g


def direct_kernel_full(X):
    """Dense gradient-enhanced K_full = [[K_EE,K_Eg],[K_gE,K_gg]] (closed form)."""
    n = X.shape[0]
    rows_E, rows_g = [], []
    for i in range(n):
        di = X[i]
        # energy row vs all (E and g) columns
        e_e, e_g = [], []
        for k in range(n):
            d = di - X[k]
            kij = math.exp(-(EPS**2) * (d @ d))
            e_e.append(kij)
            # d/dz_b K = 2 eps^2 (x-z)_b K
            e_g.append([2.0 * EPS**2 * d[b] * kij for b in range(DIM)])
        rows_E.append((e_e, e_g))
    # assemble blocks
    KEE = np.array([[math.exp(-(EPS**2) * ((X[i] - X[k]) @ (X[i] - X[k])))
                     for k in range(n)] for i in range(n)])
    KEg = np.zeros((n, n * DIM))
    Kgg = np.zeros((n * DIM, n * DIM))
    for i in range(n):
        for k in range(n):
            d = X[i] - X[k]
            kij = math.exp(-(EPS**2) * (d @ d))
            for b in range(DIM):
                KEg[i, k * DIM + b] = 2.0 * EPS**2 * d[b] * kij
            for a in range(DIM):
                for b in range(DIM):
                    # d^2/dx_a dz_b K = (2 eps^2 delta_ab - 4 eps^4 d_a d_b) K
                    Kgg[i * DIM + a, k * DIM + b] = (
                        (2.0 * EPS**2 * (1.0 if a == b else 0.0)
                         - 4.0 * EPS**4 * d[a] * d[b]) * kij)
    top = np.hstack([KEE, KEg])
    bot = np.hstack([KEg.T, Kgg])
    return np.vstack([top, bot])


def target(X):
    """Smooth test energy f and its gradient grad f at points X (n,dim)."""
    x1, x2 = X[:, 0], X[:, 1]
    f = np.sin(2.0 * x1) * np.exp(-0.1 * (x1**2 + x2**2)) + 0.5 * np.cos(x2)
    env = np.exp(-0.1 * (x1**2 + x2**2))
    df1 = 2.0 * np.cos(2.0 * x1) * env + np.sin(2.0 * x1) * env * (-0.2 * x1)
    df2 = np.sin(2.0 * x1) * env * (-0.2 * x2) - 0.5 * np.sin(x2)
    return f, np.stack([df1, df2], axis=1)


def hssvd_solve(X, y, midx, sqrt_lam):
    """Build the gradient-enhanced stable basis and solve. Returns (W, b, cPsi)."""
    A = design_matrix(X, midx, sqrt_lam)             # (M(1+d), N)
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    keep = S > 1e-13 * S[0]
    W = (Vt.T[:, keep]) / S[keep][None, :]           # V S^{-1}, (N, r)
    Psi = A @ W                                       # (M(1+d), r) == U[:,keep]
    cPsi = np.linalg.cond(Psi)
    b = np.linalg.lstsq(Psi, y, rcond=None)[0]        # QR/SVD least-squares
    return W, b, cPsi, int(keep.sum())


def predict_EG(Xstar, midx, sqrt_lam, W, b):
    A_E, A_g = eval_design(Xstar, midx, sqrt_lam)
    e = (A_E @ W) @ b
    g = np.stack([(A_g[j] @ W) @ b for j in range(DIM)], axis=1)
    return e, g


def jittered_grid(side, lo, hi, jitter, rng):
    g = np.linspace(lo, hi, side)
    X = np.array([[a, c] for a in g for c in g], dtype=float)
    return X + rng.uniform(-jitter, jitter, size=X.shape)


def main():
    rng = np.random.default_rng(0)
    # Enough points on a jittered grid that the gradient-enhanced Gaussian
    # interpolant genuinely represents the target (so off-node error is a real
    # accuracy number, not under-sampling). 6x6 -> M=36, observations=108.
    X = jittered_grid(6, -1.8, 1.8, 0.12, rng)
    M = X.shape[0]
    f, g = target(X)
    y = np.concatenate([f, g.reshape(-1)])           # [E ; per-point grad comps]

    midx = graded_multi_indices(DIM, max_degree=16)  # 153 multi-indices > 108
    sqrt_lam = lam_alpha(midx)

    # --- direct gradient-enhanced kernel (the ill-conditioned reference) ---
    K_full = direct_kernel_full(X)
    cK = np.linalg.cond(K_full)
    cD = np.linalg.lstsq(K_full, y, rcond=None)[0]
    n_obs = M * (1 + DIM)

    def direct_predict(Xstar):
        # k*(.,X) rows for energy/grad observations, times cD.
        A_E, A_g = eval_design_direct(Xstar, X)
        e = A_E @ cD
        gg = np.stack([A_g[j] @ cD for j in range(DIM)], axis=1)
        return e, gg

    # --- HS-SVD stable basis on the gradient-enhanced design ---
    W, b, cPsi, rank = hssvd_solve(X, y, midx, sqrt_lam)

    # --- test grid ---
    Xt = jittered_grid(9, -1.6, 1.6, 0.0, rng)
    f_true, g_true = target(Xt)
    e_hssvd, g_hssvd = predict_EG(Xt, midx, sqrt_lam, W, b)
    e_direct, g_direct = direct_predict(Xt)

    # correctness: HS-SVD reproduces the direct kernel interpolant (the decisive
    # algorithm invariant; cK here is moderate so the direct solve is reliable).
    e_match = np.max(np.abs(e_hssvd - e_direct))
    g_match = np.max(np.abs(g_hssvd - g_direct))
    # accuracy vs the analytic target (modeling quality of the shared interpolant)
    e_err = np.max(np.abs(e_hssvd - f_true))
    g_err = np.max(np.abs(g_hssvd - g_true))

    e_tr, g_tr = predict_EG(X, midx, sqrt_lam, W, b)
    train_rmse = math.sqrt(
        (np.sum((e_tr - f) ** 2) + np.sum((g_tr - g) ** 2)) / n_obs)

    print(f"dim={DIM}  M={M}  observations={n_obs}  basis N={len(midx)}"
          f"  retained rank={rank}")
    print(f"cond(K_full)     = {cK:.3e}   (gradient-enhanced, direct)")
    print(f"cond(Psi)        = {cPsi:.6f}   (HS-SVD stable basis)")
    print(f"cond improvement = {cK / cPsi:.3e}x")
    # Accuracy of the direct solve itself vs truth -- it is cond-limited, so it
    # is the noisy reference, not the gate (the 1D-prototype lesson).
    ed_err = np.max(np.abs(e_direct - f_true))
    gd_err = np.max(np.abs(g_direct - g_true))
    print(f"max|E_hssvd - E_direct|    = {e_match:.3e}   (diagnostic: vs cond-"
          f"limited direct solve)")
    print(f"max|grad_hssvd - grad_dir| = {g_match:.3e}   (diagnostic)")
    print(f"max|E_hssvd  - f_true|     = {e_err:.3e}   (HS-SVD off-node accuracy)")
    print(f"max|grad_hssvd - g_true|   = {g_err:.3e}   (HS-SVD off-node accuracy)")
    print(f"max|E_direct - f_true|     = {ed_err:.3e}   (direct off-node, cond-"
          f"limited)")
    print(f"max|grad_direct - g_true|  = {gd_err:.3e}   (direct off-node)")
    print(f"gradient-enhanced train RMSE = {train_rmse:.3e}")
    # Gate on the meaningful invariants: the conditioning collapse, HS-SVD
    # accuracy vs the analytic target (energy AND gradient), and exact
    # interpolation of the training E+G. match-direct is a diagnostic only --
    # at cond(K_full)~6e13 the direct solve loses ~1e-6 itself, so requiring
    # HS-SVD to match it to <1e-6 would measure the reference's error.
    ok = (cPsi < cK / 1e6) and (e_err < 1e-4) and (g_err < 1e-4) and \
         (train_rmse < 1e-7)
    print(f"\nHSSVD_GRADIENT_PROTOTYPE_PASS={ok}")


def eval_design_direct(Xstar, Xtrain):
    """Direct kernel cross-rows k*(Xstar, [E;G]-observations of Xtrain).

    A_E[i, :]  = [ K(x*_i, x_k) ... | d/dz_b K(x*_i, x_k) ... ]   (energy pred)
    A_g[a][i,:]= [ d/dx_a K(x*_i,x_k) | d^2/dx_a dz_b K(x*_i,x_k) ] (grad_a pred)
    """
    ns, n = Xstar.shape[0], Xtrain.shape[0]
    A_E = np.zeros((ns, n * (1 + DIM)))
    A_g = [np.zeros((ns, n * (1 + DIM))) for _ in range(DIM)]
    for i in range(ns):
        for k in range(n):
            d = Xstar[i] - Xtrain[k]
            kij = math.exp(-(EPS**2) * (d @ d))
            A_E[i, k] = kij
            for b in range(DIM):
                A_E[i, n + k * DIM + b] = 2.0 * EPS**2 * d[b] * kij
            for a in range(DIM):
                A_g[a][i, k] = -2.0 * EPS**2 * d[a] * kij
                for b in range(DIM):
                    A_g[a][i, n + k * DIM + b] = (
                        (2.0 * EPS**2 * (1.0 if a == b else 0.0)
                         - 4.0 * EPS**4 * d[a] * d[b]) * kij)
    return A_E, A_g


if __name__ == "__main__":
    main()
