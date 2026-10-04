#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.12", "numpy>=1.26"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
"""Predictive-mean sensitivity and a local hyperparameter variance correction.

For a fixed training target y and hyperparameters theta,

    mu(theta) = k(theta)^T C(theta)^-1 y,
    v(theta)  = k**(theta) - k(theta)^T C(theta)^-1 k(theta).

The law of total variance is

    Var[f* | y] = E_theta[v(theta)] + Var_theta[mu(theta)].

A local Gaussian approximation theta ~ N(theta0, Sigma) gives the
between-mean contribution g^T Sigma g, where g = d mu / d theta at theta0.
For a Laplace approximation, Sigma is the inverse of the positive-definite
Hessian of the chosen negative log posterior at its interior mode. An NLML
Hessian represents that posterior only with a flat prior in the same
coordinates. Ties and fixed parameters require the Hessian and sensitivity
in their allowed subspace.

Adding g^T Sigma g to v(theta0) approximates only the between-mean term.
It does not replace E_theta[v(theta)] by an equality or prove that the
marginal variance exceeds v(theta0). The expected conditional-variance expansion contains
one-half trace(Sigma Hessian(v)), which can have either sign and is of the
same order in Sigma. The exact discrete-posterior counterexample below has
a unique MAP point and marginal variance strictly below its MAP variance.

The checks cover the full mean derivative, finite-difference agreement,
nonnegativity for an SPD information matrix, and that counterexample.
They do not establish molecular calibration, a runtime bound, or fewer
oracle calls. Solves use C = K + noise I; their numerical conditioning and
the conditioning of the hyperparameter information matrix remain separate.
"""

from __future__ import annotations

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import numpy as np
import sympy as sp

RNG = np.random.default_rng(0xDEC0_FFEE)


# ---------------------------------------------------------------------------
# A small but real gradient-free SE GP in descriptor space, theta = log-scales.
# The Hadamard structure dG/dl = G (Had) M1 carries over from the gradient-
# enhanced derivation (scripts/derive_directional_curvature_fold.py).
# ---------------------------------------------------------------------------
def se_kernel(Q1, Q2, log_sigma2, log_eps2):
    sigma2 = np.exp(log_sigma2)
    eps2 = np.exp(log_eps2)
    d2 = np.sum(Q1**2, 1)[:, None] - 2 * Q1 @ Q2.T + np.sum(Q2**2, 1)[None, :]
    return sigma2 * np.exp(-eps2 * d2), d2


def build(Q, y, qstar, theta, noise):
    log_sigma2, log_eps2 = theta
    K, _ = se_kernel(Q, Q, log_sigma2, log_eps2)
    G = K + noise * np.eye(len(Q))
    kstar, _ = se_kernel(Q, qstar[None, :], log_sigma2, log_eps2)  # N x 1
    kstar = kstar[:, 0]
    kss = np.exp(log_sigma2)  # k(x*,x*) = sigma^2
    Ginv = np.linalg.inv(G)
    alpha = Ginv @ y
    mu = kstar @ alpha
    var = kss - kstar @ (Ginv @ kstar)
    return dict(K=K, G=G, Ginv=Ginv, alpha=alpha, kstar=kstar, kss=kss, mu=mu, var=var)


def dG_dtheta(st, theta, Q):
    """dG/dtheta_m, m in {log_sigma2, log_eps2}. Hadamard structure."""
    log_sigma2, log_eps2 = theta
    eps2 = np.exp(log_eps2)
    d2 = np.sum(Q**2, 1)[:, None] - 2 * Q @ Q.T + np.sum(Q**2, 1)[None, :]
    K = st["K"]
    dG_dlogsig = K.copy()  # d/d log_sigma2: K * 1
    dG_dlogeps = K * (-eps2 * d2)  # d/d log_eps2: K * (-eps2 d2)
    return [dG_dlogsig, dG_dlogeps]


def dkstar_dtheta(st, theta, Q, qstar):
    log_sigma2, log_eps2 = theta
    eps2 = np.exp(log_eps2)
    dq2 = np.sum((Q - qstar[None, :]) ** 2, 1)
    ks = st["kstar"]
    dks_dlogsig = ks.copy()
    dks_dlogeps = ks * (-eps2 * dq2)
    return [dks_dlogsig, dks_dlogeps]


def analytic_dmu(st, theta, Q, qstar):
    """d mu*/d theta_m = (dk*)^T alpha - k*^T G^-1 (dG) G^-1 y."""
    dG = dG_dtheta(st, theta, Q)
    dks = dkstar_dtheta(st, theta, Q, qstar)
    Ginv, alpha, ks = st["Ginv"], st["alpha"], st["kstar"]
    out = []
    for m in range(2):
        term1 = dks[m] @ alpha
        term2 = ks @ (Ginv @ (dG[m] @ alpha))
        out.append(term1 - term2)
    return np.array(out)


def part1_dmu_dvar_closed_form() -> None:
    N, d = 14, 3
    Q = RNG.standard_normal((N, d))
    y = RNG.standard_normal(N)
    qstar = RNG.standard_normal(d)
    theta = np.array([np.log(1.3), np.log(0.7)])
    noise = 0.05
    st = build(Q, y, qstar, theta, noise)
    g_an = analytic_dmu(st, theta, Q, qstar)

    # finite-difference check
    h = 1e-6
    g_fd = np.zeros(2)
    for m in range(2):
        tp = theta.copy()
        tp[m] += h
        tm = theta.copy()
        tm[m] -= h
        g_fd[m] = (
            build(Q, y, qstar, tp, noise)["mu"] - build(Q, y, qstar, tm, noise)["mu"]
        ) / (2 * h)
    rel = np.max(np.abs(g_an - g_fd) / (np.abs(g_fd) + 1e-12))
    print(f"[1] d mu*/d theta: analytic vs FD rel = {rel:.2e}  g = {g_an}")
    assert rel < 1e-6, "analytic mean-sensitivity mismatch"
    print("[1] OK  closed-form predictive-mean sensitivity matches (Hadamard dG, dk*).")


def nlml_hessian_fd(Q, y, theta, noise):
    """NLML Hessian H by finite difference (the fold computes this analytically)."""

    def nlml(th):
        K, _ = se_kernel(Q, Q, th[0], th[1])
        G = K + noise * np.eye(len(Q))
        L = np.linalg.cholesky(G)
        a = np.linalg.solve(L, y)
        return (
            0.5 * a @ a + np.sum(np.log(np.diag(L))) + 0.5 * len(y) * np.log(2 * np.pi)
        )

    h = 1e-4
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            tpp = theta.copy()
            tpp[i] += h
            tpp[j] += h
            tpm = theta.copy()
            tpm[i] += h
            tpm[j] -= h
            tmp = theta.copy()
            tmp[i] -= h
            tmp[j] += h
            tmm = theta.copy()
            tmm[i] -= h
            tmm[j] -= h
            H[i, j] = (nlml(tpp) - nlml(tpm) - nlml(tmp) + nlml(tmm)) / (4 * h * h)
    return 0.5 * (H + H.T)


def part2_local_between_mean_term() -> None:
    """Check g^T H^-1 g for an SPD local information matrix."""
    N, d = 16, 3
    Q = RNG.standard_normal((N, d))
    y = RNG.standard_normal(N)
    theta = np.array([np.log(1.1), np.log(0.6)])
    noise = 0.05
    H = nlml_hessian_fd(Q, y, theta, noise)
    evals = np.linalg.eigvalsh(H)
    print(
        f"[2] NLML Hessian eigenvalues = {evals}  (SPD at a min: {np.all(evals > 0)})"
    )
    assert np.all(evals > 0), "local information matrix must be SPD"
    Hinv = np.linalg.inv(H)
    worst_drop = 0.0
    for _ in range(200):
        qstar = RNG.standard_normal(d) * 1.5
        st = build(Q, y, qstar, theta, noise)
        g = analytic_dmu(st, theta, Q, qstar)
        drop = g @ (Hinv @ g)  # Linearized between-mean variance.
        assert drop >= -1e-12
        worst_drop = max(worst_drop, drop / max(st["var"], 1e-12))
    print(
        f"[2] OK  local between-mean correction g^T H^-1 g >= 0; up to "
        f"{100 * worst_drop:.1f}% of the MAP variance at off-data x*."
    )


def part3_nonnegative_local_correction() -> None:
    """Adding a PSD quadratic form cannot decrease the chosen baseline."""
    N, d = 16, 3
    Q = RNG.standard_normal((N, d))
    y = RNG.standard_normal(N)
    theta = np.array([np.log(1.1), np.log(0.6)])
    noise = 0.05
    H = nlml_hessian_fd(Q, y, theta, noise)
    assert np.all(np.linalg.eigvalsh(H) > 0), "local information matrix must be SPD"
    Hinv = np.linalg.inv(H)
    bad = 0
    for _ in range(500):
        qstar = RNG.standard_normal(d) * 1.5
        st = build(Q, y, qstar, theta, noise)
        g = analytic_dmu(st, theta, Q, qstar)
        var_map = st["var"]
        var_corr = var_map + g @ (Hinv @ g)
        if var_corr < var_map - 1e-12:
            bad += 1
    assert bad == 0
    print(
        "[3] OK  baseline plus local correction >= baseline at all 500 test points; "
        "this does not compare against the exact marginal variance."
    )


def part4_symbolic_mean_sensitivity() -> None:
    """Differentiate an arbitrary affine 2-by-2 covariance and cross vector."""
    t = sp.symbols("t", real=True)
    a, b, c, da, db, dc = sp.symbols("a b c da db dc", real=True)
    u, v, du, dv, y0, y1 = sp.symbols("u v du dv y0 y1", real=True)
    covariance = sp.Matrix([[a, b], [b, c]])
    derivative = sp.Matrix([[da, db], [db, dc]])
    cross = sp.Matrix([u, v])
    cross_derivative = sp.Matrix([du, dv])
    target = sp.Matrix([y0, y1])
    alpha = covariance.inv() * target
    mean = (
        (cross + t * cross_derivative).T * (covariance + t * derivative).inv() * target
    )[0]
    expected = (
        cross_derivative.T * alpha - cross.T * covariance.inv() * derivative * alpha
    )[0]
    assert sp.factor(sp.diff(mean, t).subs(t, 0) - expected) == 0
    print("[4] OK  exact mean derivative includes both cross and training terms.")


def part5_map_is_not_a_marginal_variance_bound() -> None:
    """A scalar GP with a unique MAP amplitude disproves a general bound."""
    # One zero-valued observation, observation-noise variance one, and query
    # at that observation: mu(m)=0 and v(m)=m/(m+1). A discrete posterior on
    # log amplitude has masses (1/4, 1/2, 1/4) at log(1), log(3), log(9).
    # Its unique MAP amplitude is three; every conditional mean is zero.
    amplitudes = [sp.Integer(1), sp.Integer(3), sp.Integer(9)]
    weights = [sp.Rational(1, 4), sp.Rational(1, 2), sp.Rational(1, 4)]
    marginal = sum(w * m / (m + 1) for w, m in zip(weights, amplitudes))
    map_variance = sp.Rational(3, 4)
    assert marginal == sp.Rational(29, 40)
    assert marginal < map_variance
    assert map_variance - marginal == sp.Rational(1, 40)
    print("[5] OK  exact marginal variance 29/40 < MAP variance 3/4.")


def main() -> int:
    print("== Predictive sensitivity and local variance propagation ==")
    part1_dmu_dvar_closed_form()
    part2_local_between_mean_term()
    part3_nonnegative_local_correction()
    part4_symbolic_mean_sensitivity()
    part5_map_is_not_a_marginal_variance_bound()
    print("Mean-sensitivity and local-variance identities verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
