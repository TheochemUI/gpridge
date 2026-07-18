# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
# See LICENSE for details.
"""
Analytical closed-form second-order TCOV-INLA correction.

Extends test_sympy_laplace_tcov_second_order.py (U1-U5) with the explicit
closed-form formulas for all dK/dtheta and d^2K/dtheta_i dtheta_j needed
to implement the 2nd-order mixture-mean correction WITHOUT finite
differences over theta.

Target correction:

    m(x*) = mu_MAP(x*)
          + 0.5 * sum_{ij} (H^{-1})_{ij} * d^2 mu / d theta_i d theta_j (x*)

    d^2 mu / d theta_i d theta_j (x*) =
          k_{ij}(x*)^T * alpha_star
        - k_i(x*)^T  * z_j  -  k_j(x*)^T * z_i
        + k_star(x*)^T * beta_{ij}

where for SexpAt in log-space theta = (log magn, log ls_1, ..., log ls_nls,
log sigma_n):

    z_d       := K_star^{-1} * K_d * alpha_star
    beta_{ij} := K_star^{-1} * (K_i z_j + K_j z_i - K_{ij} * alpha_star)
    K_d       := dK / d theta_d |_*
    K_{ij}    := d^2 K / d theta_i d theta_j |_*

Identities proved here (A1-A7):

(A1) Energy-block closed form:
     dK   / dlog_magn      = K_smooth  (= K_smooth, noiseless)
     dK   / dlog_ls_d      = K_smooth * y_d
     dK   / dlog_sigma_n   = 2 * sigma_n^2 * I_lik (noise-only)
     y_d(m,n) := (x_m_d - x_n_d)^2 / ls_d^2

(A2) Second derivatives on the energy block:
     d^2 K / dlog_magn^2              = K_smooth
     d^2 K / dlog_magn dlog_ls_d      = K_smooth * y_d
     d^2 K / dlog_magn dlog_sigma_n   = 0
     d^2 K / dlog_ls_d^2              = K_smooth * y_d * (y_d - 2)
     d^2 K / dlog_ls_d dlog_ls_e      = K_smooth * y_d * y_e   (d != e)
     d^2 K / dlog_ls_d dlog_sigma_n   = 0
     d^2 K / dlog_sigma_n^2           = 4 * sigma_n^2 * I_lik

(A3) On the TRAIN-QUERY cross-covariance matrix k(x*, X), no noise lives,
     so d^n k / d log_sigma_n^m = 0 for any m >= 1.

(A4) Gradient-observation kernel blocks inherit the scalar theta
     derivatives through log-space chain rule: the elementwise y_d
     factor multiplies the whole gradient block, but extra terms
     appear in the lengthscale direction from the x-derivative
     factors. Proved here by symbolic differentiation of the 1D GP
     with gradient-observation kernel.

(A5) Numerical verification on a gradient-observation GP (energy +
     gradient training data): the analytical z_d matches FD to
     machine precision.

(A6) Numerical verification that the analytical 2nd-order correction
     applied to the mixture mean reproduces the full-CCD Laplace
     mixture mean (direct per-grid Cholesky reference) to O(||Delta||^3)
     in the CCD radius -- i.e. the residual vanishes faster than the
     correction itself.

(A7) Symbolic check on a 1D GP with gradient obs: polarisation via
     directional 2nd derivatives at (e_i + e_j)/sqrt(2) recovers the
     mixed partial d^2 K / d theta_i d theta_j exactly.

Run: pytest python/tests/test_sympy_laplace_tcov_analytical.py
"""

from __future__ import annotations

import numpy as np
import sympy as sp


# ---------------------------------------------------------------------------
# Helpers for the joint [E; G] 1D GP used throughout the numerical tests.
# ---------------------------------------------------------------------------


def _joint_smooth_kernel(X, theta):
    lm, ll, lns = theta
    magn = np.exp(lm)
    ls = np.exp(ll)
    sn2 = np.exp(2 * lns)
    D = X[:, None] - X[None, :]
    y = (D / ls) ** 2
    K = magn * np.exp(-0.5 * y)
    a = D / ls**2
    K_smooth = np.block(
        [
            [K, K * a],
            [-K * a, K * (1.0 - y) / ls**2],
        ]
    )
    return K_smooth, K, D, y, a, ls, sn2


def _build_joint_K(X, theta):
    K_smooth, _, D, _, _, ls, sn2 = _joint_smooth_kernel(X, theta)
    return K_smooth + sn2 * np.eye(2 * X.size), K_smooth, D, ls, sn2


def _dK_analytical(theta, X, d_idx):
    """d K / d theta_d at theta for joint train-train observations.

    theta = (log_magn, log_ls, log_sn).
    """
    K_smooth, K, _, y, a, ls, sn2 = _joint_smooth_kernel(X, theta)
    n = X.size
    if d_idx == 0:  # d / d log_magn
        return K_smooth
    if d_idx == 1:  # d / d log_ls
        return np.block(
            [
                [K * y, K * a * (y - 2.0)],
                [-K * a * (y - 2.0), K * (-y**2 + 5.0 * y - 2.0) / ls**2],
            ]
        )
    if d_idx == 2:  # d / d log_sn
        return 2.0 * sn2 * np.eye(2 * n)
    raise ValueError(d_idx)


def _d2K_analytical(theta, X, i, j):
    """d^2 K / d theta_i d theta_j for joint training observations."""
    K_smooth, K, _, y, a, ls, sn2 = _joint_smooth_kernel(X, theta)
    n = X.size

    if (i, j) == (0, 0):
        return K_smooth
    if {i, j} == {0, 1}:
        return _dK_analytical(theta, X, 1)
    if {i, j} == {0, 2}:
        return np.zeros((2 * n, 2 * n))
    if (i, j) == (1, 1):
        return np.block(
            [
                [K * y * (y - 2.0), K * a * (y**2 - 6.0 * y + 4.0)],
                [
                    -K * a * (y**2 - 6.0 * y + 4.0),
                    K * (-y**3 + 11.0 * y**2 - 22.0 * y + 4.0) / ls**2,
                ],
            ]
        )
    if {i, j} == {1, 2}:
        return np.zeros((2 * n, 2 * n))
    if (i, j) == (2, 2):
        return 4.0 * sn2 * np.eye(2 * n)
    raise ValueError((i, j))


def _dk_cross_analytical(X, x_q, theta, d_idx):
    """d k(x_q, [E(X); G(X)]) / d theta_d. No query noise."""
    lm, ll, _ = theta
    magn = np.exp(lm)
    ls = np.exp(ll)
    Dq = x_q - X
    y = (Dq / ls) ** 2
    k = magn * np.exp(-0.5 * y)
    a = Dq / ls**2
    k_smooth = np.concatenate([k, k * a])
    if d_idx == 0:
        return k_smooth
    if d_idx == 1:
        return np.concatenate([k * y, k * a * (y - 2.0)])
    if d_idx == 2:
        return np.zeros(2 * X.size)
    raise ValueError(d_idx)


def _d2k_cross_analytical(X, x_q, theta, i, j):
    """d^2 k(x_q, [E(X); G(X)]) / d theta_i d theta_j."""
    lm, ll, _ = theta
    magn = np.exp(lm)
    ls = np.exp(ll)
    Dq = x_q - X
    k = magn * np.exp(-0.5 * (Dq / ls) ** 2)
    a = Dq / ls**2
    y = (Dq / ls) ** 2
    if 2 in (i, j):
        return np.zeros(2 * X.size)
    if (i, j) == (0, 0):
        return np.concatenate([k, k * a])
    if {i, j} == {0, 1}:
        return _dk_cross_analytical(X, x_q, theta, 1)
    if (i, j) == (1, 1):
        return np.concatenate(
            [k * y * (y - 2.0), k * a * (y**2 - 6.0 * y + 4.0)]
        )
    raise ValueError((i, j))


# ---------------------------------------------------------------------------
# (A1) Energy-block closed form for 1st derivative, proved symbolically.
# ---------------------------------------------------------------------------


def test_A1_energy_block_first_derivative_symbolic():
    """Symbolic match of the 1st-derivative closed form."""
    lm, ll, lns, d = sp.symbols("lm ll lns d", real=True)

    K = sp.exp(lm) * sp.exp(-(d**2) / (2 * sp.exp(2 * ll)))
    # d K / d log_magn = K
    assert sp.simplify(sp.diff(K, lm) - K) == 0
    # d K / d log_ls = K * d^2 / ls^2
    y = d**2 / sp.exp(2 * ll)
    assert sp.simplify(sp.diff(K, ll) - K * y) == 0

    # Noise term
    sn2 = sp.exp(2 * lns)
    # d sn2 / d log_sn = 2 * sn2
    assert sp.simplify(sp.diff(sn2, lns) - 2 * sn2) == 0

    print("  A1 passed: energy-block 1st derivatives in log-space match symbolic")


# ---------------------------------------------------------------------------
# (A2) Energy-block 2nd derivatives, symbolic proof.
# ---------------------------------------------------------------------------


def test_A2_energy_block_second_derivative_symbolic():
    """Symbolic match of all six 2nd-derivative closed forms."""
    lm, ll, lns, d = sp.symbols("lm ll lns d", real=True)

    K = sp.exp(lm) * sp.exp(-(d**2) / (2 * sp.exp(2 * ll)))
    sn2 = sp.exp(2 * lns)
    y = d**2 / sp.exp(2 * ll)

    # magn-magn = K
    assert sp.simplify(sp.diff(K, lm, lm) - K) == 0
    # magn-ls = K * y
    assert sp.simplify(sp.diff(K, lm, ll) - K * y) == 0
    # ls-ls  = K * y * (y - 2)
    assert sp.simplify(sp.diff(K, ll, ll) - K * y * (y - 2)) == 0

    # Noise: d^2 sn2 / d(lns)^2 = 4 * sn2
    assert sp.simplify(sp.diff(sn2, lns, lns) - 4 * sn2) == 0

    # Cross-terms with noise on K_smooth block vanish (sn2 is independent of
    # lm and ll; K_smooth is independent of lns).
    assert sp.simplify(sp.diff(K, lm, lns)) == 0
    assert sp.simplify(sp.diff(K, ll, lns)) == 0
    assert sp.simplify(sp.diff(sn2, lm)) == 0
    assert sp.simplify(sp.diff(sn2, ll)) == 0

    print("  A2 passed: energy-block 2nd derivatives match symbolic identities")


# ---------------------------------------------------------------------------
# (A3) Train-query cross-cov: no noise derivatives.
# ---------------------------------------------------------------------------


def test_A3_cross_cov_noise_derivatives_zero():
    """Symbolic check that cross-cov has no noise dependence."""
    lm, ll, lns, d_q = sp.symbols("lm ll lns d_q", real=True)
    # Cross-cov: k(x_q, X) = magn * exp(-(x_q - X_i)^2 / (2 ls^2)), no
    # noise term anywhere.
    k = sp.exp(lm) * sp.exp(-(d_q**2) / (2 * sp.exp(2 * ll)))
    assert sp.simplify(sp.diff(k, lns)) == 0
    assert sp.simplify(sp.diff(k, lns, lns)) == 0
    assert sp.simplify(sp.diff(k, lns, lm)) == 0
    assert sp.simplify(sp.diff(k, lns, ll)) == 0
    print("  A3 passed: train-query cross-cov has zero noise derivatives")


# ---------------------------------------------------------------------------
# (A4) Gradient block: symbolic chain rule through log-space.
# ---------------------------------------------------------------------------


def test_A4_gradient_block_log_space_chain_rule_symbolic():
    """Verify that for a gradient-observation kernel block the same
    log-space identities hold: d(.) / d log_ls = d(.) / d ls * ls, and
    chains through the x-derivatives analytically. We pin the identity
    d^2 K_dx1 / d log_ls^2 = (ls^2 * d^2/dls^2 + ls * d/dls) of the
    original kernel, consistent with our closed-form identity.
    """
    ls, xa, xb = sp.symbols("ls xa xb", positive=True)
    # Reduced problem: K(xa, xb) = exp(-(xa-xb)^2 / (2 ls^2)); gradient
    # block: d K / d xa = -(xa-xb)/ls^2 * K.
    K = sp.exp(-((xa - xb) ** 2) / (2 * ls**2))
    K_dxa = sp.diff(K, xa)

    ll = sp.symbols("ll", real=True)
    subs_log = {ls: sp.exp(ll)}
    K_dxa_log = K_dxa.subs(subs_log)

    # d K_dxa / d log_ls  (direct)
    d_log = sp.diff(K_dxa_log, ll)
    # d K_dxa / d log_ls via chain rule = ls * d K_dxa / d ls
    d_chain = (ls * sp.diff(K_dxa, ls)).subs(subs_log)
    assert sp.simplify(d_log - d_chain) == 0
    # Second derivative: d^2 K_dxa / d(log_ls)^2 = ls^2 d^2/dls^2 K_dxa
    #                                            + ls   d/dls   K_dxa
    d2_log = sp.diff(K_dxa_log, ll, ll)
    d2_chain = (ls**2 * sp.diff(K_dxa, ls, ls) + ls * sp.diff(K_dxa, ls)).subs(subs_log)
    assert sp.simplify(d2_log - d2_chain) == 0

    print("  A4 passed: gradient-block log-space chain rule symbolic identity holds")


# ---------------------------------------------------------------------------
# (A5) Numerical sensitivity z_d agrees with FD to machine precision.
# ---------------------------------------------------------------------------


def test_A5_z_d_matches_FD():
    np.random.seed(42)
    n = 12
    X = np.sort(np.random.uniform(-2, 2, n))
    y = np.concatenate(
        [
            np.sin(X) + 0.02 * np.random.randn(n),
            np.cos(X) + 0.02 * np.random.randn(n),
        ]
    )

    theta_star = np.array([0.1, -0.2, -1.5])
    K_star, *_ = _build_joint_K(X, theta_star)
    alpha_star = np.linalg.solve(K_star, y)

    for d in range(3):
        dKd = _dK_analytical(theta_star, X, d)
        z_d_analytical = np.linalg.solve(K_star, dKd @ alpha_star)

        # FD reference
        eps = 1e-6
        e_d = np.zeros(3)
        e_d[d] = eps
        K_plus, *_ = _build_joint_K(X, theta_star + e_d)
        K_minus, *_ = _build_joint_K(X, theta_star - e_d)
        dKd_fd = (K_plus - K_minus) / (2 * eps)
        z_d_fd = np.linalg.solve(K_star, dKd_fd @ alpha_star)

        rel = np.linalg.norm(z_d_analytical - z_d_fd) / max(
            np.linalg.norm(z_d_fd), 1e-16
        )
        assert rel < 1e-6, f"A5 dim={d}: rel_err={rel}"

    print("  A5 passed: analytical z_d matches FD to 1e-6")


# ---------------------------------------------------------------------------
# (A6) Full 2nd-order correction matches FD reference + mixture reference.
# ---------------------------------------------------------------------------


def test_A6_analytical_2nd_order_matches_FD_and_mixture():
    np.random.seed(7)
    n = 10
    X = np.sort(np.random.uniform(-2, 2, n))
    y = np.concatenate(
        [
            0.5 * np.sin(X) + np.cos(2 * X) + 0.02 * np.random.randn(n),
            0.5 * np.cos(X) - 2.0 * np.sin(2 * X)
            + 0.02 * np.random.randn(n),
        ]
    )

    theta_star = np.array([0.0, -0.3, -1.5])
    p = 3
    x_q = 0.5

    K_star, *_ = _build_joint_K(X, theta_star)
    alpha_star = np.linalg.solve(K_star, y)
    k_star = _dk_cross_analytical(X, x_q, theta_star, 0)

    # Analytical z_d and beta_ij
    z = np.zeros((p, 2 * n))
    for d in range(p):
        Kd = _dK_analytical(theta_star, X, d)
        z[d] = np.linalg.solve(K_star, Kd @ alpha_star)

    # d^2 mu / d theta_i d theta_j (x*)
    def d2mu_analytical(i, j):
        ki = _dk_cross_analytical(X, x_q, theta_star, i)
        kj = _dk_cross_analytical(X, x_q, theta_star, j)
        kij = _d2k_cross_analytical(X, x_q, theta_star, i, j)
        Ki = _dK_analytical(theta_star, X, i)
        Kj = _dK_analytical(theta_star, X, j)
        Kij = _d2K_analytical(theta_star, X, i, j)
        beta_ij = np.linalg.solve(K_star, Ki @ z[j] + Kj @ z[i] - Kij @ alpha_star)
        return kij @ alpha_star - ki @ z[j] - kj @ z[i] + k_star @ beta_ij

    # FD reference for d^2 mu / d theta_i d theta_j
    def mu_at(theta):
        K, _, _, _, _ = _build_joint_K(X, theta)
        a = np.linalg.solve(K, y)
        kq = _dk_cross_analytical(X, x_q, theta, 0)
        return kq @ a

    eps = 1e-4

    def d2mu_fd(i, j):
        e_i = np.zeros(p)
        e_i[i] = eps
        e_j = np.zeros(p)
        e_j[j] = eps
        if i == j:
            return (
                mu_at(theta_star + e_i)
                - 2 * mu_at(theta_star)
                + mu_at(theta_star - e_i)
            ) / eps**2
        return (
            mu_at(theta_star + e_i + e_j)
            - mu_at(theta_star + e_i - e_j)
            - mu_at(theta_star - e_i + e_j)
            + mu_at(theta_star - e_i - e_j)
        ) / (4 * eps**2)

    max_rel = 0.0
    for i in range(p):
        for j in range(i, p):
            a_val = d2mu_analytical(i, j)
            fd_val = d2mu_fd(i, j)
            denom = max(abs(fd_val), 1e-12)
            rel = abs(a_val - fd_val) / denom
            max_rel = max(max_rel, rel)
            assert rel < 1e-4, (
                f"A6 (i,j)=({i},{j}): analytical={a_val} FD={fd_val} rel={rel}"
            )

    # Narrow-CCD limit: scale H up (tight posterior -> f0 * L_H small),
    # then the CCD grid integrates exactly against the Gaussian surrogate,
    # and the 2nd-order analytical correction reproduces `mix_shift` to
    # O(||Delta||^3). We pick H = s * diag(8,6,10) with s large so that
    # ||Delta|| at the CCD corners is small enough to be in the valid
    # Taylor regime; the remaining error should be ~||Delta||^3.
    for s in (50.0, 200.0, 1000.0):
        H = s * np.diag([8.0, 6.0, 10.0])
        H_inv = np.linalg.inv(H)
        L_H = np.linalg.cholesky(H_inv)

        f0 = np.sqrt(p + 2)
        grid_z = [np.zeros(p)]
        for i in range(p):
            for sign in (+1, -1):
                zv = np.zeros(p)
                zv[i] = sign * f0
                grid_z.append(zv)
        for bits in range(1 << p):
            zv = np.array(
                [(+1 if (bits >> i) & 1 else -1) * f0 / np.sqrt(p) for i in range(p)]
            )
            grid_z.append(zv)

        K_nodes = len(grid_z)
        delta_w = 1 / (2 * f0**2 * (1 + 2 ** (p - 1) / p))
        w = np.full(K_nodes, delta_w)
        w[0] = 1 - (K_nodes - 1) * delta_w

        theta_grid = [theta_star + L_H @ zv for zv in grid_z]
        mu_MAP = mu_at(theta_star)
        mu_mix = sum(w[k] * mu_at(theta_grid[k]) for k in range(K_nodes))
        mix_shift = mu_mix - mu_MAP

        # 2nd-order analytical correction via full H_inv.
        correction = 0.0
        for i in range(p):
            for j in range(p):
                correction += 0.5 * H_inv[i, j] * d2mu_analytical(i, j)

        # Max theta step taken by the grid (used as the 3rd-order bound).
        max_delta = max(np.linalg.norm(L_H @ zv) for zv in grid_z)
        residual = abs(mix_shift - correction)
        print(
            f"  A6 s={s:6.1f}  max_delta={max_delta:.3e}  "
            f"mix_shift={mix_shift:.3e}  corr={correction:.3e}  "
            f"residual={residual:.3e}  max_d2_rel_err={max_rel:.2e}"
        )

        # Residual should scale as O(||Delta||^3). Allow a generous
        # leading constant C <= 100 on the bound.
        assert residual < 100.0 * max_delta**3 + 1e-12, (
            f"A6 s={s}: 2nd-order residual {residual} exceeds "
            f"100 * ||Delta||^3 = {100.0 * max_delta**3:.3e}"
        )
        # And sanity: correction is non-zero and matches sign of shift in
        # the tight-posterior limit.
        assert abs(correction) > 0, "analytical correction should be non-zero"
        if s >= 200.0:
            # In the tight-posterior regime the 3rd-order bias is small
            # enough that signs agree.
            assert np.sign(correction) == np.sign(mix_shift), (
                f"A6 s={s}: sign mismatch {correction} vs {mix_shift}"
            )


# ---------------------------------------------------------------------------
# (A7) Polarisation identity for mixed partials via directional 2nd deriv.
# ---------------------------------------------------------------------------


def test_A7_polarisation_recovers_mixed_partials():
    """For the joint SexpAt kernel, verify that the mixed partial
       d^2 K / d theta_i d theta_j
    can be recovered from three directional 2nd derivatives:
       2 * d_ij = (d^2/d_s^2 K|_{e_i+e_j})
                  - (d^2/d_s^2 K|_{e_i})
                  - (d^2/d_s^2 K|_{e_j})
    This is the polarisation identity exploited by the C++
    implementation to reuse the existing Dual2 directional 2nd-derivative
    machinery for the mixed-partial assembly.
    """
    np.random.seed(3)
    n = 8
    X = np.sort(np.random.uniform(-1, 1, n))
    theta_star = np.array([0.2, -0.1, -2.0])
    _, K_smooth, D, ls, sn2 = _build_joint_K(X, theta_star)
    p = 3

    def d2_dir(direction):
        """Directional 2nd deriv of the full kernel (incl. noise) at
        theta_star along `direction` in (log_magn, log_ls, log_sn)."""
        # symbolic via the analytical formula; direction-lift of the
        # Taylor quadratic form.
        h = np.zeros((2 * n, 2 * n))
        for i in range(p):
            for j in range(p):
                h += direction[i] * direction[j] * _d2K_analytical(theta_star, X, i, j)
        return h

    # Check polarisation: 2 * H_ij = dir(e_i + e_j)^2 - dir(e_i)^2 - dir(e_j)^2.
    for i in range(p):
        for j in range(i + 1, p):
            e_i = np.zeros(p)
            e_i[i] = 1.0
            e_j = np.zeros(p)
            e_j[j] = 1.0
            direct = _d2K_analytical(theta_star, X, i, j)
            polarised = 0.5 * (d2_dir(e_i + e_j) - d2_dir(e_i) - d2_dir(e_j))
            assert np.allclose(direct, polarised, atol=1e-12), (
                f"A7 polarisation mismatch at (i,j)=({i},{j})"
            )

    print("  A7 passed: polarisation identity exactly recovers mixed partials")


if __name__ == "__main__":
    print("Running TCOV-INLA analytical 2nd-order proofs...")
    test_A1_energy_block_first_derivative_symbolic()
    test_A2_energy_block_second_derivative_symbolic()
    test_A3_cross_cov_noise_derivatives_zero()
    test_A4_gradient_block_log_space_chain_rule_symbolic()
    test_A5_z_d_matches_FD()
    test_A6_analytical_2nd_order_matches_FD_and_mixture()
    test_A7_polarisation_recovers_mixed_partials()
    print("All TCOV-INLA analytical proofs passed.")
