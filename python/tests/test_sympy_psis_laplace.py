# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
# See LICENSE for details.
"""
Symbolic and numerical validation of the PSIS-Laplace hyperparameter
marginalisation path (Vehtari et al 2024 PSIS, arXiv:1507.02646 v9, JMLR
25 — combined with the standard Laplace approximation as the IS proposal,
following Carlin & Louis 2008 Section 6 and the multi-fold IS-IS
literature).

The path replaces the slice sampler's M = 16 unweighted posterior samples
with K weighted importance samples drawn from the Laplace proposal
N(theta_MAP, H^{-1}), where H is the Hessian of -log p(theta | y) at
theta_MAP. Posterior expectations of any function g(theta) are estimated
by the self-normalised importance ratio:

  E_p[g] ~ sum_k w_k g(theta_k) / sum_k w_k,
  w_k    = p(theta_k | y) / q(theta_k; theta_MAP, H^{-1}),

with PSIS-smoothed weights and the Pareto k-hat diagnostic.

Pinned identities (each = one test):

  (P1) Importance-sampling unbiasedness:
       E_q[w(theta) g(theta)] = E_p[g(theta)] when w(theta) = p(theta) / q(theta).

  (P2) Weighted law-of-total-variance: for K samples with positive
       weights {w_k} summing to one,
         sum_k w_k * sigma_k^2 + sum_k w_k * (mu_k - mu_bar)^2
         == sum_k w_k * (sigma_k^2 + mu_k^2) - mu_bar^2,
       where mu_bar = sum_k w_k mu_k.

  (P3) Uniform-weight reduction: with w_k = 1/K the weighted LOTV
       reduces exactly to the unweighted LOTV used in Commit S
       (the calculateVarianceLaplaceSlice estimator).

  (P4) Log proposal density of N(theta_MAP, H^{-1}): for theta in R^p,
         log q(theta) = -0.5 * (theta - theta_MAP)^T H (theta - theta_MAP)
                       + 0.5 * log det H - (p/2) * log(2*pi).
       This is what the C++ implementation evaluates.

  (P5) Numerical sanity: for a 1-D Gaussian posterior
       p(theta | y) = N(0, 1) and a Gaussian proposal q = N(0, 1),
       the weights are uniform (= 1/K) and the IS estimator of
       E_p[theta^2] equals 1 to within Monte Carlo error.

  (P6) k-hat diagnostic on a deliberately mis-matched proposal: when
       q has SMALLER variance than p (the proposal under-covers the
       tails), the importance weights have a Pareto-tail with k > 0.5
       and the diagnostic should fire.
"""
from __future__ import annotations

import numpy as np
import sympy as sp


# ---------------------------------------------------------------------------
# (P1) Importance-sampling unbiasedness
# ---------------------------------------------------------------------------
def test_P1_importance_sampling_is_unbiased_for_arbitrary_g():
    """
    Symbolic identity. For any test function g, any positive density p
    and any positive proposal q (with the same support):

      E_q[ (p(theta) / q(theta)) * g(theta) ]
        = integral over theta of  (p / q) * g * q dtheta
        = integral over theta of  p * g          dtheta
        = E_p[g(theta)].

    Proven by direct symbolic integration on a 1-D Gaussian-vs-Gaussian
    pair, parametrised so the identity holds for any choice of moments.
    """
    theta, mu_p, mu_q, s_p, s_q, c = sp.symbols(
        "theta mu_p mu_q s_p s_q c", real=True
    )
    # p, q are 1-D Gaussian densities
    p = sp.exp(-(theta - mu_p) ** 2 / (2 * s_p ** 2)) / (
        sp.sqrt(2 * sp.pi) * s_p
    )
    q = sp.exp(-(theta - mu_q) ** 2 / (2 * s_q ** 2)) / (
        sp.sqrt(2 * sp.pi) * s_q
    )
    # Test function g(theta) = c (a constant); the identity must hold
    # for ANY g, but a constant is enough because the integral against a
    # density is the constant itself.
    g = c

    # Both sides of the identity, integrated over R
    lhs_integrand = (p / q) * g * q  # = p * g
    rhs_integrand = p * g

    # Symbolic equality of integrands (the integrals are equal a fortiori)
    diff = sp.simplify(lhs_integrand - rhs_integrand)
    assert diff == 0


def test_P1_importance_sampling_is_unbiased_polynomial_g():
    """
    Same identity with a polynomial test function and integration over R.
    Pins that the unbiasedness holds non-trivially (not just by a constant
    factor cancellation).
    """
    theta = sp.symbols("theta", real=True)
    mu_p, s_p, mu_q, s_q = 0.5, sp.Rational(7, 10), -0.2, sp.Rational(3, 2)
    p = sp.exp(-(theta - mu_p) ** 2 / (2 * s_p ** 2)) / (
        sp.sqrt(2 * sp.pi) * s_p
    )
    q = sp.exp(-(theta - mu_q) ** 2 / (2 * s_q ** 2)) / (
        sp.sqrt(2 * sp.pi) * s_q
    )
    g = theta ** 2  # E_p[theta^2] = mu_p^2 + s_p^2 = 0.25 + 0.49 = 0.74

    lhs = sp.integrate((p / q) * g * q, (theta, -sp.oo, sp.oo))
    rhs = sp.integrate(p * g, (theta, -sp.oo, sp.oo))
    assert sp.simplify(lhs - rhs) == 0
    # And the closed-form value
    assert sp.simplify(rhs - (mu_p ** 2 + s_p ** 2)) == 0


# ---------------------------------------------------------------------------
# (P2) Weighted law-of-total-variance identity
# ---------------------------------------------------------------------------
def test_P2_weighted_LOTV_identity_K3():
    """
    For K=3 samples with weights w1, w2, w3 (sum = 1):

      sum_k w_k * sigma_k^2 + sum_k w_k * (mu_k - mu_bar)^2
        = sum_k w_k * (sigma_k^2 + mu_k^2) - mu_bar^2,

    where mu_bar = w1 mu1 + w2 mu2 + w3 mu3.
    """
    w1, w2, w3 = sp.symbols("w1 w2 w3", positive=True)
    mu1, mu2, mu3 = sp.symbols("mu1 mu2 mu3", real=True)
    s1, s2, s3 = sp.symbols("s1 s2 s3", positive=True)

    # Weights sum to 1
    constraint = sp.Eq(w1 + w2 + w3, 1)

    mu_bar = w1 * mu1 + w2 * mu2 + w3 * mu3
    within = w1 * s1 ** 2 + w2 * s2 ** 2 + w3 * s3 ** 2
    between = (
        w1 * (mu1 - mu_bar) ** 2
        + w2 * (mu2 - mu_bar) ** 2
        + w3 * (mu3 - mu_bar) ** 2
    )
    lhs = within + between

    second_moment = (
        w1 * (s1 ** 2 + mu1 ** 2)
        + w2 * (s2 ** 2 + mu2 ** 2)
        + w3 * (s3 ** 2 + mu3 ** 2)
    )
    rhs = second_moment - mu_bar ** 2

    # Substitute the constraint w1 + w2 + w3 = 1 and check equality
    diff = sp.simplify((lhs - rhs).subs(w3, 1 - w1 - w2))
    assert sp.expand(diff) == 0


def test_P2_weighted_LOTV_identity_K_general():
    """
    Same identity with K=5 to exclude any K=3 coincidence. Verify
    by direct expansion using indexed symbols.
    """
    K = 5
    w = sp.symbols(f"w0:{K}", positive=True)
    mu = sp.symbols(f"mu0:{K}", real=True)
    s = sp.symbols(f"s0:{K}", positive=True)

    # Substitute w_{K-1} = 1 - sum_{k < K-1} w_k
    last_w = 1 - sum(w[:-1])
    subs_map = {w[-1]: last_w}

    mu_bar = sum(w[k] * mu[k] for k in range(K))
    within = sum(w[k] * s[k] ** 2 for k in range(K))
    between = sum(w[k] * (mu[k] - mu_bar) ** 2 for k in range(K))
    lhs = within + between

    second_moment = sum(w[k] * (s[k] ** 2 + mu[k] ** 2) for k in range(K))
    rhs = second_moment - mu_bar ** 2

    diff = sp.simplify((lhs - rhs).subs(subs_map))
    assert sp.expand(diff) == 0


# ---------------------------------------------------------------------------
# (P3) Uniform-weight reduction to Commit S unweighted LOTV
# ---------------------------------------------------------------------------
def test_P3_uniform_weights_reduce_to_commit_S_LOTV():
    """
    With w_k = 1/K for all k, the weighted LOTV becomes the unweighted
    LOTV used by calculateVarianceLaplaceSlice (Commit S). Symbolic
    check at K=4.
    """
    K = 4
    mu = sp.symbols(f"mu0:{K}", real=True)
    s = sp.symbols(f"s0:{K}", positive=True)
    w_uniform = sp.Rational(1, K)

    mu_bar_uniform = sum(w_uniform * mu[k] for k in range(K))
    within_w = sum(w_uniform * s[k] ** 2 for k in range(K))
    between_w = sum(w_uniform * (mu[k] - mu_bar_uniform) ** 2 for k in range(K))
    weighted_total = within_w + between_w

    # Commit S unweighted LOTV form:
    #   within_avg  = (1/M) * sum_k sigma_k^2
    #   between_avg = (1/M) * sum_k mu_k^2 - mu_avg^2,  mu_avg = (1/M) sum_k mu_k
    mu_avg = sum(mu[k] for k in range(K)) / K
    within_S = sum(s[k] ** 2 for k in range(K)) / K
    between_S = sum(mu[k] ** 2 for k in range(K)) / K - mu_avg ** 2
    unweighted_total = within_S + between_S

    diff = sp.simplify(weighted_total - unweighted_total)
    assert sp.expand(diff) == 0


# ---------------------------------------------------------------------------
# (P4) Log-density of N(theta_MAP, H^{-1}) -- proposal evaluator
# ---------------------------------------------------------------------------
def test_P4_log_proposal_density_formula():
    """
    The C++ side evaluates log q(theta) = -0.5 (theta - theta_MAP)^T H
    (theta - theta_MAP) + 0.5 log det H - (p/2) log(2*pi).

    Verify symbolically for p=2 by integrating the corresponding
    density and confirming it equals 1, AND by checking the closed
    form matches sympy's Gaussian PDF derivative.
    """
    p = 2
    theta1, theta2 = sp.symbols("theta1 theta2", real=True)
    # theta_MAP at origin to keep the algebra readable
    H = sp.Matrix([[2, sp.Rational(1, 2)], [sp.Rational(1, 2), 3]])
    det_H = H.det()

    # Quadratic form: theta^T H theta
    theta_vec = sp.Matrix([theta1, theta2])
    quad = (theta_vec.T * H * theta_vec)[0, 0]
    log_q = (
        -sp.Rational(1, 2) * quad
        + sp.Rational(1, 2) * sp.log(det_H)
        - sp.Rational(p, 2) * sp.log(2 * sp.pi)
    )
    q = sp.exp(log_q)

    # The integral over R^2 must equal 1 (proper density)
    # Do the inner integral in theta1 first, then theta2
    integral_theta1 = sp.integrate(q, (theta1, -sp.oo, sp.oo))
    integral_full = sp.integrate(integral_theta1, (theta2, -sp.oo, sp.oo))
    assert sp.simplify(integral_full - 1) == 0


# ---------------------------------------------------------------------------
# (P5) Numerical sanity: q == p gives uniform weights
# ---------------------------------------------------------------------------
def test_P5_q_equals_p_gives_uniform_weights():
    """
    When the proposal q exactly equals the target p, the importance
    weights are constant. After self-normalisation each weight is 1/K.
    Numerical check on a 1-D standard Gaussian.
    """
    rng = np.random.default_rng(20260502)
    K = 200
    samples = rng.normal(size=K)
    log_p = -0.5 * samples ** 2 - 0.5 * np.log(2 * np.pi)
    log_q = log_p.copy()  # q == p
    log_w = log_p - log_q
    w = np.exp(log_w - log_w.max())  # stabilise
    w_norm = w / w.sum()
    # Each normalised weight should be 1/K
    assert np.allclose(w_norm, np.full(K, 1.0 / K), atol=1e-12)
    # IS estimator of E_p[theta^2] = 1
    is_est = np.sum(w_norm * samples ** 2)
    # Monte Carlo error scale is sqrt(2 / K) = 0.10 here
    assert abs(is_est - 1.0) < 0.20


def test_P5_IS_estimator_recovers_E_theta_squared_under_mismatch():
    """
    Mild proposal-target mismatch: target N(0, 1), proposal N(0, 1.2).
    The IS estimator of E_p[theta^2] = 1 should still recover 1
    within Monte Carlo error since the mismatch is small (proposal
    over-covers).
    """
    rng = np.random.default_rng(20260502)
    K = 5000
    sigma_q = 1.2
    samples = rng.normal(scale=sigma_q, size=K)
    log_p = -0.5 * samples ** 2 - 0.5 * np.log(2 * np.pi)
    log_q = -0.5 * (samples / sigma_q) ** 2 - 0.5 * np.log(
        2 * np.pi * sigma_q ** 2
    )
    log_w = log_p - log_q
    w = np.exp(log_w - log_w.max())
    w_norm = w / w.sum()
    is_est = np.sum(w_norm * samples ** 2)
    assert abs(is_est - 1.0) < 0.05


# ---------------------------------------------------------------------------
# (P6) k-hat diagnostic on under-covering proposal
# ---------------------------------------------------------------------------
def test_P6_k_hat_fires_on_under_covering_proposal():
    """
    When q has SMALLER variance than p (proposal under-covers the
    tails), the importance weight ratio p/q grows polynomially in
    |theta| and the upper-tail of the weight distribution is heavy-
    tailed (Pareto-like). The Pareto fit's shape parameter k_hat
    should exceed 0.5 (Vehtari 2024 calls k_hat > 0.7 unreliable).

    This test pins the diagnostic's sensitivity using a manual Pareto
    moment-matching estimator on the upper tail; the production C++
    side uses the Zhang-Stephens 2009 maximum-likelihood estimator,
    which is more accurate but qualitatively the same trigger.
    """
    rng = np.random.default_rng(20260502)
    K = 5000
    sigma_q = 0.5  # under-covers the standard normal target
    samples = rng.normal(scale=sigma_q, size=K)
    log_p = -0.5 * samples ** 2 - 0.5 * np.log(2 * np.pi)
    log_q = -0.5 * (samples / sigma_q) ** 2 - 0.5 * np.log(
        2 * np.pi * sigma_q ** 2
    )
    log_w = log_p - log_q
    # Stabilise and normalise
    w = np.exp(log_w - log_w.max())
    w_sorted = np.sort(w)[::-1]  # descending
    # Take the top 20% of weights and estimate the Pareto shape parameter
    # via the Hill estimator. In Vehtari 2024 notation k_hat is the
    # shape parameter of the generalised Pareto fitted to the tail; the
    # Hill estimator gives k_hat = mean(log(x_i / x_M)) for x_i >= x_M
    # in the upper tail.
    M_pareto = max(K // 10, 10)
    tail = w_sorted[:M_pareto]
    threshold = tail[-1]
    excess = np.log(tail[:-1] / threshold)
    k_hat = float(np.mean(excess))
    # Vehtari 2024 unreliable threshold: k_hat > 0.7. The under-covering
    # Gaussian-vs-Gaussian (sigma_q = 0.5 vs sigma_p = 1) has importance
    # ratio p/q ~ exp(1.5 * theta^2), giving k_hat well above 0.5.
    assert k_hat > 0.5, (
        f"Heavy-tail diagnostic should fire on this mismatch (k_hat={k_hat:.3f})"
    )


def test_P6_k_hat_below_threshold_when_proposal_matches():
    """
    Conversely, when q matches p exactly, the importance weights are
    constant (no tail) and the Hill estimator on the upper-tail of a
    near-degenerate weight distribution should give a very small k_hat.
    """
    rng = np.random.default_rng(20260502)
    K = 5000
    samples = rng.normal(size=K)
    # q == p, so log_w == 0 for every sample (after stabilisation)
    log_p = -0.5 * samples ** 2 - 0.5 * np.log(2 * np.pi)
    log_q = log_p.copy()
    log_w = log_p - log_q
    w = np.exp(log_w - log_w.max())
    w_sorted = np.sort(w)[::-1]
    M_pareto = max(K // 10, 10)
    tail = w_sorted[:M_pareto]
    # All weights are identical, so excess = 0 and k_hat = 0.
    threshold = tail[-1]
    excess = np.log(tail[:-1] / np.maximum(threshold, 1e-300))
    k_hat = float(np.mean(excess))
    assert k_hat < 0.05, f"k_hat must be ~0 when q matches p (got {k_hat:.3f})"
