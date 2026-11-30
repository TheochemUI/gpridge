#!/usr/bin/env python3
"""Standalone NumPy/SciPy reference derivation of the GP golden values.

Computes from first principles (without loading libgpr_engine.so, libgpr_optim.so,
or any C++/Rust code) the mathematical quantities asserted in:
  1. tests/gpr/potentials/GprEngineLoaderContractTest.cpp and
     crates/spectral-instanton/src/gpridge_directional.rs
     (2D cubic-perturbed saddle residual GP with outlier at (0, 0.6),
      posterior Hessian entry H_yy at query (0, 0.35)).
  2. rust/gpr_optim-sys/tests/smoke.rs and
     crates/spectral-instanton/src/gpridge_directional.rs
     (1D cubic-perturbed saddle residual GP with outlier at x = 0.4,
      posterior Hessian H_xx at query x = 0.2).
  3. tests/gpr/potentials/GprEngineLoaderContractTest.cpp
     (6D 2-atom Lennard-Jones residual GP [hssvd] smallest kept eigenvalue
      lambda_8(K) vs largest eigenvalue lambda_1(K) = sr(0)^2 for mutant h01).

Recorded reference environment: numpy=1.26.4, scipy=1.11.4.
Uses unblocked IEEE-754 math.fsum Cholesky and triangular substitution on the
small (M <= 28) covariance matrices so the MAP trajectory is bit-identical
across OpenBLAS, Netlib, MKL, and thread counts.
"""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import math
import numpy as np
import scipy
from scipy.optimize import minimize


def chol_inv_and_solve_fsum(K_mat, y_vec):
    """BLAS-independent Cholesky inverse, solve, and logdet via math.fsum."""
    n = K_mat.shape[0]
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = L[i]
        for j in range(i):
            row_j = L[j]
            s = math.fsum(row_i[k] * row_j[k] for k in range(j))
            row_i[j] = (float(K_mat[i, j]) - s) / row_j[j]
        s = math.fsum(row_i[k] * row_i[k] for k in range(i))
        d = float(K_mat[i, i]) - s
        if d <= 0.0 or not math.isfinite(d):
            raise np.linalg.LinAlgError("Matrix is not positive definite")
        row_i[i] = math.sqrt(d)

    # Forward substitution L * Z = I (lower triangular Z)
    Z = [[0.0] * n for _ in range(n)]
    for j in range(n):
        Z[j][j] = 1.0 / L[j][j]
        for i in range(j + 1, n):
            row_i = L[i]
            s = math.fsum(row_i[k] * Z[k][j] for k in range(j, i))
            Z[i][j] = -s / row_i[i]

    # invK = Z^T * Z
    invK = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i, n):
            val = math.fsum(Z[k][i] * Z[k][j] for k in range(j, n))
            invK[i, j] = val
            invK[j, i] = val

    # Solve L * u = y, L^T * alpha = u
    u = [0.0] * n
    for i in range(n):
        row_i = L[i]
        s = math.fsum(row_i[k] * u[k] for k in range(i))
        u[i] = (float(y_vec[i]) - s) / row_i[i]
    alpha = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        s = math.fsum(L[k][i] * float(alpha[k]) for k in range(i + 1, n))
        alpha[i] = (u[i] - s) / L[i][i]

    logdet = 2.0 * math.fsum(math.log(L[i][i]) for i in range(n))
    y_dot_alpha = math.fsum(float(y_vec[i]) * float(alpha[i]) for i in range(n))
    return invK, alpha, logdet, y_dot_alpha


def median_cpp(values):
    """Matches funcmin::mapMedianInPlace in gpr/ml/MapObjective.h:168."""
    s = sorted(float(x) for x in values)
    m = len(s)
    if m == 0:
        return 0.0
    return s[m // 2] if (m % 2 == 1) else 0.5 * (s[m // 2 - 1] + s[m // 2])


def robust_mad_variance(block):
    """Matches funcmin::mapRobustMadVariance in gpr/ml/MapObjective.h:180."""
    med = median_cpp(block)
    abs_dev = [abs(float(x) - med) for x in block]
    mad = median_cpp(abs_dev)
    sigma_robust = 1.4826 * mad
    robust_var = sigma_robust * sigma_robust
    if math.isfinite(robust_var) and robust_var > 0.0:
        return robust_var
    mean = float(np.mean(block))
    return float(np.mean((np.asarray(block) - mean) ** 2))


def force_implied_signal_variance(R_opt, E_opt_std, G_opt_std, w_init):
    """Matches funcmin::mapForceImpliedSignalVariance in gpr/ml/MapObjective.h:220."""
    n_e = R_opt.shape[0]
    dof = R_opt.shape[1]
    n_atoms = dof // 3
    if n_atoms < 2 or (dof % 3 != 0):
        return 0.0
    inv_l2 = []
    for i in range(1, len(w_init)):
        ell = math.exp(float(w_init[i]))
        if ell > 0.0 and math.isfinite(ell):
            inv_l2.append(1.0 / (ell * ell))
    if not inv_l2:
        return 0.0
    inv_r2 = []
    for row in range(n_e):
        for i in range(n_atoms - 1):
            for j in range(i + 1, n_atoms):
                delta = R_opt[row, 3 * i : 3 * i + 3] - R_opt[row, 3 * j : 3 * j + 3]
                r2 = float(np.dot(delta, delta))
                if r2 > 0.0 and math.isfinite(r2):
                    inv_r2.append(1.0 / r2)
    if not inv_r2:
        return 0.0
    med_inv_l2 = median_cpp(inv_l2)
    med_inv_r2 = median_cpp(inv_r2)
    j_med = med_inv_l2 * med_inv_r2 * med_inv_r2
    if not (j_med > 0.0 and math.isfinite(j_med)):
        return 0.0
    grad_vec = G_opt_std.T.reshape(-1)
    grad_mad_var = robust_mad_variance(grad_vec)
    if not (math.isfinite(grad_mad_var) and grad_mad_var > 0.0):
        return 0.0
    return grad_mad_var / j_med


def build_sexpat_kernel_and_grads(Q, J, w):
    """Exact Hermite SExpAt covariance matrix K and dK/dw_0, dK/dw_1.

    Matches gpr::PairLocalKernel::SExpAt in gpr/covariance_functions/PairLocalKernel.cpp:228
    and AuxiliaryFunctionality::assembleVectorFromEnergyAndGradient (column-major G).
    """
    N, P, D = J.shape
    s2_f = math.exp(float(w[0]))
    ell = math.exp(float(w[1]))
    c = 2.0 / (ell * ell)

    diff_Q = Q[:, None, :] - Q[None, :, :]
    s = np.sum(diff_Q * diff_Q, axis=2) / (ell * ell)
    K_EE = s2_f * np.exp(-s)

    dQ_J1 = np.sum(diff_Q[:, :, :, None] * J[:, None, :, :], axis=2)
    dQ_J2 = np.sum(diff_Q[:, :, :, None] * J[None, :, :, :], axis=2)
    J1_J2 = np.sum(J[:, None, :, :, None] * J[None, :, :, None, :], axis=2)
    outer_dQ = dQ_J1[:, :, :, None] * dQ_J2[:, :, None, :]

    K_EG = (K_EE[:, :, None] * c * dQ_J2).transpose(0, 2, 1).reshape(N, N * D)
    K_GE = K_EG.T
    K_GG = (
        (K_EE[:, :, None, None] * c * (J1_J2 - c * outer_dQ))
        .transpose(2, 0, 3, 1)
        .reshape(N * D, N * D)
    )
    K = np.block([[K_EE, K_EG], [K_GE, K_GG]])

    dK0 = K.copy()
    dK1_EE = 2.0 * s * K_EE
    dK1_EG = (
        ((2.0 * s[:, :, None] - 2.0) * K_EE[:, :, None] * c * dQ_J2)
        .transpose(0, 2, 1)
        .reshape(N, N * D)
    )
    dK1_GE = dK1_EG.T
    dK1_GG = (
        (
            K_EE[:, :, None, None]
            * c
            * (
                (2.0 * s[:, :, None, None] - 2.0) * J1_J2
                - (2.0 * s[:, :, None, None] - 4.0) * c * outer_dQ
            )
        )
        .transpose(2, 0, 3, 1)
        .reshape(N * D, N * D)
    )
    dK1 = np.block([[dK1_EE, dK1_EG], [dK1_GE, dK1_GG]])
    return K, dK0, dK1


def solve_embedded_residual_gp(
    X_train,
    E_raw,
    G_raw,
    x_ref,
    E_ref,
    H_ref,
    x_query,
    scale_factor=12.0,
    opt_subset=None,
):
    """Standalone reference for embedded 1D/2D residual GP (GprEngineAbi.cpp)."""
    dx = X_train - x_ref[None, :]
    E_train = E_raw - (E_ref + 0.5 * np.einsum("ni,ij,nj->n", dx, H_ref, dx))
    G_train = G_raw - dx @ H_ref.T

    N, d = X_train.shape
    rms = math.sqrt(float(np.sum(dx * dx)) / float(N))
    max_abs = float(np.linalg.norm(dx.reshape(-1), ord=np.inf))
    L = scale_factor * float(d + 4) * (rms + max_abs)

    R_train = np.full((N, 3), L, dtype=float)
    G_emb = np.zeros((N, 3), dtype=float)
    R_train[:, :d] += dx
    G_emb[:, :d] = G_train

    anchors = np.array(
        [[0.0, 0.0, 0.0], [L, 0.0, 0.0], [0.0, L, 0.0], [0.0, 0.0, L]],
        dtype=float,
    )
    Q_train = np.zeros((N, 4), dtype=float)
    J_train = np.zeros((N, 4, 3), dtype=float)
    for p in range(4):
        diff = R_train - anchors[p][None, :]
        r2 = np.sum(diff * diff, axis=1)
        r = np.sqrt(r2)
        Q_train[:, p] = 1.0 / r
        J_train[:, p, :] = -diff / (r * r2)[:, None]

    rho0_init = float(np.sqrt(np.sum(np.var(Q_train, axis=0, ddof=0))))
    y_mean = float(np.mean(E_train))
    y_scale = float(np.std(E_train, ddof=1))
    diag_noise = 1e-8 / (y_scale * y_scale) + 1e-5

    opt_idx = list(range(N)) if opt_subset is None else list(opt_subset)
    Q_opt, J_opt, R_opt = Q_train[opt_idx], J_train[opt_idx], R_train[opt_idx]
    N_opt = len(opt_idx)
    E_opt_std = (E_train[opt_idx] - y_mean) / y_scale
    G_opt_std = G_emb[opt_idx] / y_scale
    y_opt = np.concatenate([E_opt_std, G_opt_std.T.reshape(-1)])
    M_opt = y_opt.size

    rho0_opt = float(np.sqrt(np.sum(np.var(Q_opt, axis=0, ddof=0))))
    w0 = np.array([0.0, math.log(rho0_init)], dtype=float)

    barrier_strength = min(1e-4 + 1e-3 * float(N_opt), 0.5)
    energy_var = robust_mad_variance(E_opt_std)
    force_var = force_implied_signal_variance(R_opt, E_opt_std, G_opt_std, w0)
    signal_variance = max(energy_var, force_var, 1e-6)
    use_magn_ceiling = signal_variance > 1e-6
    max_log_magn = math.log(100.0 * signal_variance)
    half_cauchy_A_sq = 2.0 * signal_variance

    def map_obj_and_grad(w):
        if (
            (use_magn_ceiling and w[0] >= max_log_magn)
            or w[0] < -20.0
            or w[0] > 20.0
            or w[1] < -20.0
            or w[1] > 10.0
        ):
            return 1e30, np.zeros(2)
        s2_f = math.exp(float(w[0]))
        K, dK0, dK1 = build_sexpat_kernel_and_grads(Q_opt, J_opt, w)
        K_noisy = K.copy()
        K_noisy[np.diag_indices(M_opt)] += diag_noise
        try:
            invK, alpha, logdet, y_dot_alpha = chol_inv_and_solve_fsum(K_noisy, y_opt)
        except np.linalg.LinAlgError:
            return 1e30, np.zeros(2)
        nlml = (
            0.5 * y_dot_alpha
            + 0.5 * logdet
            + 0.5 * float(M_opt) * math.log(2.0 * math.pi)
        )
        W_mat = invK - np.outer(alpha, alpha)
        g0 = 0.5 * math.fsum(float(x) for x in (W_mat * dK0).flat)
        g1 = 0.5 * math.fsum(float(x) for x in (W_mat * dK1).flat)

        pen = barrier_strength * (
            math.log1p(s2_f / half_cauchy_A_sq) - 0.5 * float(w[0])
        )
        g0 += barrier_strength * (s2_f / (half_cauchy_A_sq + s2_f) - 0.5)

        r_sq = math.exp(2.0 * float(w[1])) / (rho0_opt * rho0_opt)
        pen += barrier_strength * (
            2.5 * math.log1p(r_sq / 4.0) - float(w[1]) + math.log(rho0_opt)
        )
        g1 += barrier_strength * (5.0 * r_sq / (4.0 + r_sq) - 1.0)

        if use_magn_ceiling:
            gap = max_log_magn - float(w[0])
            pen -= barrier_strength * math.log(gap)
            g0 += barrier_strength / gap

        return nlml + pen, np.array([g0, g1], dtype=float)

    def hessp(w, p):
        pn = float(np.linalg.norm(p))
        if pn == 0.0:
            return np.zeros_like(p)
        eps = 1e-5
        pu = p / pn
        _, gp = map_obj_and_grad(w + eps * pu)
        _, gm = map_obj_and_grad(w - eps * pu)
        return pn * (gp - gm) / (2.0 * eps)

    res = minimize(
        map_obj_and_grad,
        w0,
        jac=True,
        hessp=hessp,
        method="trust-ncg",
        options={"gtol": 1e-12, "initial_trust_radius": 0.2},
    )
    w = np.array(res.x, dtype=float)
    for _ in range(8):
        _, g = map_obj_and_grad(w)
        if math.hypot(float(g[0]), float(g[1])) < 1e-13:
            break
        eps = 1e-5
        _, gp0 = map_obj_and_grad(w + np.array([eps, 0.0]))
        _, gm0 = map_obj_and_grad(w - np.array([eps, 0.0]))
        _, gp1 = map_obj_and_grad(w + np.array([0.0, eps]))
        _, gm1 = map_obj_and_grad(w - np.array([0.0, eps]))
        h00 = float(gp0[0] - gm0[0]) / (2.0 * eps)
        h11 = float(gp1[1] - gm1[1]) / (2.0 * eps)
        h01 = 0.5 * (float(gp0[1] - gm0[1]) + float(gp1[0] - gm1[0])) / (2.0 * eps)
        det = h00 * h11 - h01 * h01
        if det <= 0.0:
            break
        dw0 = (h11 * float(g[0]) - h01 * float(g[1])) / det
        dw1 = (-h01 * float(g[0]) + h00 * float(g[1])) / det
        w = w - np.array([dw0, dw1], dtype=float)
    f_val, _ = map_obj_and_grad(w)
    w_opt = w
    s2_f = math.exp(float(w_opt[0]))
    ell = math.exp(float(w_opt[1]))

    # Condition posterior on all N rows using column-major gradient ordering
    K_full, _, _ = build_sexpat_kernel_and_grads(Q_train, J_train, w_opt)
    y_full = np.concatenate(
        [(E_train - y_mean) / y_scale, (G_emb / y_scale).T.reshape(-1)]
    )
    K_full[np.diag_indices(y_full.size)] += diag_noise
    _, alpha, _, _ = chol_inv_and_solve_fsum(K_full, y_full)
    alpha_E = alpha[:N]
    alpha_G = alpha[N:].reshape(3, N).T

    # Analytical posterior Hessian at x_query
    R_q = np.full((1, 3), L, dtype=float)
    R_q[0, :d] += x_query - x_ref
    Q_q = np.zeros((1, 4), dtype=float)
    J_q = np.zeros((1, 4, 3), dtype=float)
    H_Q_q = np.zeros((1, 4, 3, 3), dtype=float)
    for p in range(4):
        diff = R_q - anchors[p][None, :]
        r2 = np.sum(diff * diff, axis=1)
        r = np.sqrt(r2)
        inv_r = 1.0 / r
        inv_r3 = inv_r / r2
        inv_r5 = inv_r3 / r2
        Q_q[:, p] = inv_r
        J_q[:, p, :] = -diff * inv_r3[:, None]
        d_n = diff[0]
        H_Q_q[0, p] = 3.0 * np.outer(d_n, d_n) * inv_r5[0] - np.eye(3) * inv_r3[0]

    c = 2.0 / (ell * ell)
    diff_q = Q_q[0, None, :] - Q_train
    k_q = s2_f * np.exp(-0.5 * np.sum(diff_q * diff_q, axis=1) * c)
    beta = np.einsum("bpm,bm->bp", J_train, alpha_G)
    c_b = alpha_E + c * np.sum(diff_q * beta, axis=1)
    g_Q = np.sum(k_q[:, None] * c * (beta - c_b[:, None] * diff_q), axis=0)
    H_QQ = np.zeros((4, 4), dtype=float)
    for b in range(N):
        d_b, b_b = diff_q[b], beta[b]
        H_QQ += k_q[b] * (
            c * c * c_b[b] * np.outer(d_b, d_b)
            - c * c * (np.outer(b_b, d_b) + np.outer(d_b, b_b))
            - c * c_b[b] * np.eye(4)
        )
    H_R = J_q[0].T @ H_QQ @ J_q[0] + np.einsum("p,pij->ij", g_Q, H_Q_q[0])
    H_pred = H_ref + y_scale * H_R[:d, :d]
    return H_pred, w_opt, float(f_val)


def solve_lj_hssvd_eigenvalues():
    """Standalone reference for 6D 2-atom LJ [hssvd] eigenvalues (mutant h01)."""

    def lj_eg(x):
        bond = x[3:6] - x[0:3]
        d2 = float(np.dot(bond, bond))
        inv2 = 1.0 / d2
        inv6 = inv2**3
        inv12 = inv6**2
        e = 4.0 * (inv12 - inv6)
        dedr_over_r = (-48.0 * inv12 + 24.0 * inv6) * inv2
        g = np.zeros(6, dtype=float)
        g[0:3] = -dedr_over_r * bond
        g[3:6] = dedr_over_r * bond
        return e, g

    x_ts = np.array([0.0, 0.0, 0.0, 1.2, 0.02, 0.0], dtype=float)
    e_ts = 0.0
    H_ts = np.diag([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    R_train = np.array(
        [[0.0, 0.0, 0.0, 1.0 + 0.15 * i, 0.05 * i, 0.0] for i in range(4)],
        dtype=float,
    )
    N = R_train.shape[0]

    E_res = np.zeros(N, dtype=float)
    G_res = np.zeros((N, 6), dtype=float)
    for idx in range(N):
        e, g = lj_eg(R_train[idx])
        dx = R_train[idx] - x_ts
        e_q = e_ts + 0.5 * float(dx @ H_ts @ dx)
        g_q = H_ts @ dx
        E_res[idx] = e - e_q
        G_res[idx] = g - g_q

    y_mean = float(np.mean(E_res))
    y_scale = float(np.std(E_res, ddof=1))
    E_std = (E_res - y_mean) / y_scale
    G_std = G_res / y_scale
    y_opt = np.concatenate([E_std, G_std.T.reshape(-1)])
    M_opt = y_opt.size
    diag_noise = 1e-4 / (y_scale * y_scale) + 1e-4

    Q_train = np.zeros((N, 1), dtype=float)
    J_train = np.zeros((N, 1, 6), dtype=float)
    for a in range(N):
        bond = R_train[a, 3:6] - R_train[a, 0:3]
        r2 = float(np.dot(bond, bond))
        r = math.sqrt(r2)
        Q_train[a, 0] = 1.0 / r
        J_train[a, 0, 0:3] = bond / (r * r2)
        J_train[a, 0, 3:6] = -bond / (r * r2)

    rho0 = float(np.std(Q_train[:, 0], ddof=0))
    w0 = np.array([0.0, math.log(rho0)], dtype=float)
    barrier_strength = min(1e-4 + 1e-3 * float(N * 2), 0.5)
    energy_var = robust_mad_variance(E_std)
    force_var = force_implied_signal_variance(R_train, E_std, G_std, w0)
    signal_variance = max(energy_var, force_var, 1e-6)
    max_log_magn = math.log(100.0 * signal_variance)
    half_cauchy_A_sq = 2.0 * signal_variance

    def map_obj_and_grad(w):
        if w[0] >= max_log_magn or w[0] < -20.0 or w[1] < -20.0 or w[1] > 10.0:
            return 1e30, np.zeros(2)
        s2_f = math.exp(float(w[0]))
        K, dK0, dK1 = build_sexpat_kernel_and_grads(Q_train, J_train, w)
        K_noisy = K.copy()
        K_noisy[np.diag_indices(M_opt)] += diag_noise
        try:
            invK, alpha, logdet, y_dot_alpha = chol_inv_and_solve_fsum(K_noisy, y_opt)
        except np.linalg.LinAlgError:
            return 1e30, np.zeros(2)
        nlml = (
            0.5 * y_dot_alpha
            + 0.5 * logdet
            + 0.5 * float(M_opt) * math.log(2.0 * math.pi)
        )
        W_mat = invK - np.outer(alpha, alpha)
        g0 = 0.5 * math.fsum(float(x) for x in (W_mat * dK0).flat)
        g1 = 0.5 * math.fsum(float(x) for x in (W_mat * dK1).flat)

        pen = barrier_strength * (
            math.log1p(s2_f / half_cauchy_A_sq) - 0.5 * float(w[0])
        )
        g0 += barrier_strength * (s2_f / (half_cauchy_A_sq + s2_f) - 0.5)

        r_sq = math.exp(2.0 * float(w[1])) / (rho0 * rho0)
        pen += barrier_strength * (
            2.5 * math.log1p(r_sq / 4.0) - float(w[1]) + math.log(rho0)
        )
        g1 += barrier_strength * (5.0 * r_sq / (4.0 + r_sq) - 1.0)

        gap = max_log_magn - float(w[0])
        pen -= barrier_strength * math.log(gap)
        g0 += barrier_strength / gap
        return nlml + pen, np.array([g0, g1], dtype=float)

    def hessp(w, p):
        pn = float(np.linalg.norm(p))
        if pn == 0.0:
            return np.zeros_like(p)
        eps = 1e-5
        pu = p / pn
        _, gp = map_obj_and_grad(w + eps * pu)
        _, gm = map_obj_and_grad(w - eps * pu)
        return pn * (gp - gm) / (2.0 * eps)

    res = minimize(
        map_obj_and_grad,
        w0,
        jac=True,
        hessp=hessp,
        method="trust-ncg",
        options={"gtol": 1e-12, "initial_trust_radius": 0.2},
    )
    w = np.array(res.x, dtype=float)
    for _ in range(8):
        _, g = map_obj_and_grad(w)
        if math.hypot(float(g[0]), float(g[1])) < 1e-13:
            break
        eps = 1e-5
        _, gp0 = map_obj_and_grad(w + np.array([eps, 0.0]))
        _, gm0 = map_obj_and_grad(w - np.array([eps, 0.0]))
        _, gp1 = map_obj_and_grad(w + np.array([0.0, eps]))
        _, gm1 = map_obj_and_grad(w - np.array([0.0, eps]))
        h00 = float(gp0[0] - gm0[0]) / (2.0 * eps)
        h11 = float(gp1[1] - gm1[1]) / (2.0 * eps)
        h01 = 0.5 * (float(gp0[1] - gm0[1]) + float(gp1[0] - gm1[0])) / (2.0 * eps)
        det = h00 * h11 - h01 * h01
        if det <= 0.0:
            break
        dw0 = (h11 * float(g[0]) - h01 * float(g[1])) / det
        dw1 = (-h01 * float(g[0]) + h00 * float(g[1])) / det
        w = w - np.array([dw0, dw1], dtype=float)
    f_val, _ = map_obj_and_grad(w)
    w_opt = w
    K_opt, _, _ = build_sexpat_kernel_and_grads(Q_train, J_train, w_opt)
    eigvals = np.sort(np.linalg.eigvalsh(K_opt))[::-1]
    return float(eigvals[7]), float(eigvals[0]), w_opt, float(f_val)


def main():
    pts_2d = np.array(
        [[0.0, 0.0], [0.2, 0.0], [-0.2, 0.0], [0.0, 0.2], [0.0, -0.2], [0.0, 0.6]],
        dtype=float,
    )
    E_2d = np.array(
        [-x * x + 2.0 * y * y + 0.5 * (x**3 + y**3) for x, y in pts_2d],
        dtype=float,
    )
    G_2d = np.array(
        [[-2.0 * x + 1.5 * x * x, 4.0 * y + 1.5 * y * y] for x, y in pts_2d],
        dtype=float,
    )
    H_2d, w_2d, f_2d = solve_embedded_residual_gp(
        pts_2d,
        E_2d,
        G_2d,
        np.array([0.0, 0.0]),
        0.0,
        np.array([[-2.0, 0.0], [0.0, 4.0]]),
        np.array([0.0, 0.35]),
        scale_factor=12.0,
        opt_subset=[1, 2, 3, 4, 5],
    )

    pts_1d = np.array([[0.0], [0.02], [-0.02], [0.04], [0.4]], dtype=float)
    E_1d = np.array([-(x[0] ** 2) + 2.0 * x[0] ** 3 for x in pts_1d], dtype=float)
    G_1d = np.array([[-2.0 * x[0] + 6.0 * x[0] ** 2] for x in pts_1d], dtype=float)
    H_1d, w_1d, f_1d = solve_embedded_residual_gp(
        pts_1d,
        E_1d,
        G_1d,
        np.array([0.0]),
        0.0,
        np.array([[-2.0]]),
        np.array([0.2]),
        scale_factor=12.0,
        opt_subset=None,
    )

    eig_min_lj, eig_max_lj, w_lj, f_lj = solve_lj_hssvd_eigenvalues()

    print(
        f"=== Standalone NumPy/SciPy Golden Reference "
        f"(numpy={np.__version__}, scipy={scipy.__version__}) ==="
    )
    print(
        f"2D outlier H_yy(0, 0.35): {H_2d[1, 1]:.9f} "
        f"(w_opt=[{w_2d[0]:.6f}, {w_2d[1]:.6f}], MAP={f_2d:.4f})"
    )
    print(
        f"1D outlier H_xx(0.2):     {H_1d[0, 0]:.9f} "
        f"(w_opt=[{w_1d[0]:.6f}, {w_1d[1]:.6f}], MAP={f_1d:.5f})"
    )
    print(
        f"6D LJ [hssvd] eig_kept_min (lambda_8): {eig_min_lj:.6e} "
        f"(vs h01 mutant lambda_1={eig_max_lj:.4e}, w_opt=[{w_lj[0]:.6f}, {w_lj[1]:.6f}], MAP={f_lj:.2f})"
    )
    assert abs(H_2d[1, 1] - 5.058210722) < 5.0e-6
    assert abs(H_1d[0, 0] - 0.405713239) < 5.0e-6
    assert abs(eig_min_lj - 1.873423e-2) < 5.0e-5


if __name__ == "__main__":
    main()
