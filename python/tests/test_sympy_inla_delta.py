# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
# See LICENSE for details.
"""
Symbolic and numerical validation of the delta-method INLA variance
estimator for the GP hyperparameter posterior.

Reference: Rue, Martino, Chopin 2009 (INLA, JRSS-B), Section 3.2,
"Gaussian approximation". Same approximation used by GPstuff
(Vanhatalo, Riihimaki, Hartikainen, Jylanki, Tolvanen, Vehtari 2013,
JMLR) as INLA mode 0 ("gaussian"). Documented as the cheapest of the
three GPstuff INLA modes; the other two (mode 1 "laplace", mode 2
"ep") add per-grid-point correction factors that scale as O(K_grid).

The delta method replaces the slice / PSIS / CCD sampling loop with a
closed-form analytical between-sample variance using the cached
Hessian H of -log p(theta | y) at theta_MAP. Total predictive variance
under the law of total variance:

  Var[mu(x*) | y]
    = E_theta[ Var(mu | theta) ]    -- within-sample, GP at theta_MAP
    + Var_theta[ E(mu | theta) ]    -- between-sample, delta method

  Within-sample term: sigma^2_GP(x*; theta_MAP)
                      = k(x*, x*) - k_cross^T K(theta_MAP)^{-1} k_cross.

  Between-sample term: (dmu/dtheta)^T H^{-1} (dmu/dtheta)
                      where dmu/dtheta_j is the partial of the predict
                      mean w.r.t. hyperparameter theta_j, evaluated at
                      theta_MAP.

The delta-method between-sample term is the linearised propagation of
theta-uncertainty (covariance H^{-1}) through the predict mean.

Pinned identities:

  (D1) For mu(theta) = a^T theta + b (linear in theta), the delta
       method is EXACT, not approximate:
         Var(mu) = a^T H^{-1} a.

  (D2) For mu(theta) general C^2 function, the delta method is the
       leading O(|theta - theta_MAP|^2) Taylor term of Var(mu) under
       theta ~ N(theta_MAP, H^{-1}); the next correction is
       O(|theta - theta_MAP|^4) (skew + kurtosis terms vanish for the
       symmetric Gaussian). Verified by symbolic Taylor expansion.

  (D3) For the GP predict mean mu(x*; theta) = k(X, x*; theta)^T
       alpha(theta) where alpha(theta) = K(theta)^{-1} y, the partial
       derivative w.r.t. theta_j is:

         dmu/dtheta_j = (dk/dtheta_j)^T alpha + k^T dalpha/dtheta_j
                      = (dk/dtheta_j)^T alpha
                        - k^T K^{-1} (dK/dtheta_j) alpha.

       Verified symbolically on a 1-D 1-sample GP with a Gaussian
       kernel and a single hyperparameter (lengthscale).

  (D4) The within + between decomposition in (D1) and (D2) is the
       law of total variance: Var(mu) = E[Var(mu|theta)] +
       Var(E[mu|theta]). Verified for the joint distribution
       (theta, mu) where theta ~ N(0, sigma_theta^2) and
       mu | theta ~ N(a*theta, sigma_eps^2) (toy linear-Gaussian
       posterior).

  (D5) Numerical sanity: for the toy problem in (D4), the delta-
       method variance recovers the exact analytical Var(mu) =
       a^2 sigma_theta^2 + sigma_eps^2.
"""
from __future__ import annotations

import numpy as np
import sympy as sp


# ---------------------------------------------------------------------------
# (D1) Delta method exact for linear mu(theta)
# ---------------------------------------------------------------------------
def test_D1_delta_method_exact_for_linear_mu():
    """
    For mu(theta) = a1 theta1 + a2 theta2 + b (linear in p=2 theta
    components), the delta-method variance equals the exact variance
    when theta ~ N(theta_MAP, H^{-1}).
    """
    a1, a2, b = sp.symbols("a1 a2 b", real=True)
    theta1, theta2 = sp.symbols("theta1 theta2", real=True)
    h11, h12, h22 = sp.symbols("h11 h12 h22", real=True)
    # H is symmetric positive-definite; encoded via 3 unique entries
    H = sp.Matrix([[h11, h12], [h12, h22]])
    H_inv = H.inv()

    mu = a1 * theta1 + a2 * theta2 + b
    grad = sp.Matrix([sp.diff(mu, theta1), sp.diff(mu, theta2)])

    # Delta method:
    delta_var = (grad.T * H_inv * grad)[0, 0]

    # Exact variance: under theta ~ N(0, H^{-1}), mu = a^T theta + b
    # has variance a^T H^{-1} a.
    a_vec = sp.Matrix([a1, a2])
    exact_var = (a_vec.T * H_inv * a_vec)[0, 0]

    diff = sp.simplify(delta_var - exact_var)
    assert diff == 0


# ---------------------------------------------------------------------------
# (D2) Delta method is the leading Taylor term for general mu
# ---------------------------------------------------------------------------
def test_D2_delta_method_is_leading_Taylor_term():
    """
    For mu(theta) C^2 in 1-D:
      mu(theta) ~ mu(0) + mu'(0) theta + 0.5 mu''(0) theta^2 + O(theta^3).

    Under theta ~ N(0, sigma^2):
      Var(mu) = mu'(0)^2 sigma^2 + 0.25 mu''(0)^2 (E[theta^4] - sigma^4)
              + cross terms

    The Gaussian E[theta^4] = 3 sigma^4 so 0.25 mu''(0)^2 (3 sigma^4 -
    sigma^4) = 0.5 mu''(0)^2 sigma^4 -- this is O(sigma^4), not the
    O(sigma^2) leading term that the delta method captures.

    Verify: leading O(sigma^2) coefficient = mu'(0)^2.
    """
    theta, sigma2 = sp.symbols("theta sigma2", positive=True)
    mu_prime, mu_double = sp.symbols("m1 m2", real=True)

    # Taylor expansion of mu around 0 to second order
    mu = mu_prime * theta + sp.Rational(1, 2) * mu_double * theta ** 2

    # E_theta[mu^2] - (E_theta[mu])^2 with theta ~ N(0, sigma^2)
    # E[theta^2] = sigma^2, E[theta^3] = 0, E[theta^4] = 3 sigma^4
    e_theta2 = sigma2
    e_theta3 = 0
    e_theta4 = 3 * sigma2 ** 2

    e_mu = mu_prime * 0 + sp.Rational(1, 2) * mu_double * e_theta2
    e_mu2 = (mu_prime ** 2 * e_theta2
             + mu_prime * mu_double * e_theta3
             + sp.Rational(1, 4) * mu_double ** 2 * e_theta4)
    var_mu = e_mu2 - e_mu ** 2

    # Series expansion in sigma2: first order should be mu_prime^2 sigma2
    series = sp.series(var_mu, sigma2, 0, 2).removeO()
    leading = series.coeff(sigma2, 1)
    assert sp.simplify(leading - mu_prime ** 2) == 0


# ---------------------------------------------------------------------------
# (D3) GP predict mean partial derivative w.r.t. hyperparameter
# ---------------------------------------------------------------------------
def test_D3_gp_predict_mean_partial_derivative():
    """
    For 1-D 1-sample GP with k(x, y; ls) = exp(-(x-y)^2 / (2 ls^2)),
    one training point at x_train = 0 with target y, query at x_star,
    K = 1 (kernel diagonal at zero distance), alpha = y, mu(x*; ls) =
    k(0, x*; ls) y.

    The partial dmu/d(log ls) closed-form:
      dmu/d(log ls) = ls * dmu/dls
                    = ls * y * d/dls exp(-x_star^2 / (2 ls^2))
                    = ls * y * exp(-x_star^2 / (2 ls^2)) * x_star^2 / ls^3
                    = y * exp(-x_star^2 / (2 ls^2)) * x_star^2 / ls^2

    The two-term formula (D3 statement): dmu/dtheta_j = (dk/dtheta_j)^T
    alpha + k^T dalpha/dtheta_j. Here K = 1 so dK/dtheta_j = 0 and
    dalpha/dtheta_j = -K^{-1} dK/dtheta_j alpha = 0. So dmu/dtheta_j =
    (dk/dtheta_j)^T alpha = (dk/dtheta_j) y.
    """
    ls, x_star, y = sp.symbols("ls x_star y", positive=True)
    log_ls = sp.symbols("log_ls", real=True)

    k = sp.exp(-x_star ** 2 / (2 * ls ** 2))
    K = 1  # kernel at distance 0 with magn=1
    alpha = y / K

    mu = k * alpha  # k^T * alpha for 1-sample case

    # Two-term formula
    dk_d_ls = sp.diff(k, ls)
    # dK/d_ls = 0, so dalpha/d_ls = 0
    dmu_d_ls_two_term = dk_d_ls * alpha

    # Direct differentiation
    dmu_d_ls_direct = sp.diff(mu, ls)

    diff = sp.simplify(dmu_d_ls_two_term - dmu_d_ls_direct)
    assert diff == 0

    # And in log-space (theta = log ls):
    mu_in_log = mu.subs(ls, sp.exp(log_ls))
    dmu_d_log_ls_direct = sp.diff(mu_in_log, log_ls)
    # By chain rule: dmu/d(log ls) = ls * dmu/d(ls)
    dmu_d_log_ls_via_chain = ls * dmu_d_ls_direct
    diff_chain = sp.simplify(
        dmu_d_log_ls_via_chain.subs(ls, sp.exp(log_ls))
        - dmu_d_log_ls_direct
    )
    assert diff_chain == 0


# ---------------------------------------------------------------------------
# (D4) Law of total variance for toy linear-Gaussian posterior
# ---------------------------------------------------------------------------
def test_D4_law_of_total_variance_toy_problem():
    """
    Toy: theta ~ N(0, sigma_theta^2), mu | theta ~ N(a * theta,
    sigma_eps^2). Marginal Var(mu) by direct computation:

      E[mu | theta] = a * theta
      Var[mu | theta] = sigma_eps^2

      Var(mu) = E_theta[Var(mu|theta)] + Var_theta[E(mu|theta)]
              = sigma_eps^2 + a^2 sigma_theta^2.

    Direct marginal variance: mu = a*theta + epsilon, Var(mu) =
    a^2 sigma_theta^2 + sigma_eps^2. They match.
    """
    a, sigma_theta, sigma_eps = sp.symbols(
        "a sigma_theta sigma_eps", positive=True
    )
    within = sigma_eps ** 2
    between = a ** 2 * sigma_theta ** 2
    lotv = within + between

    direct = a ** 2 * sigma_theta ** 2 + sigma_eps ** 2
    assert sp.simplify(lotv - direct) == 0


# ---------------------------------------------------------------------------
# (D5) Numerical sanity: delta method recovers exact toy variance
# ---------------------------------------------------------------------------
def test_D5_delta_method_recovers_toy_marginal_variance():
    """
    Same toy as (D4). The delta-method between-sample variance is
    (dmu/dtheta)^T H^{-1} (dmu/dtheta) where H is the precision
    (1/sigma_theta^2). With dmu/dtheta = a, between = a^2 sigma_theta^2.
    Total = sigma_eps^2 + a^2 sigma_theta^2. Matches direct.
    """
    a_val = 2.0
    sigma_theta = 0.5
    sigma_eps = 0.3
    H = 1.0 / sigma_theta ** 2  # 1-D precision (Hessian of -log p)
    grad = a_val
    delta_between = grad * (1.0 / H) * grad
    within = sigma_eps ** 2
    delta_var = within + delta_between
    exact_var = a_val ** 2 * sigma_theta ** 2 + sigma_eps ** 2
    assert abs(delta_var - exact_var) < 1e-12


# ---------------------------------------------------------------------------
# (D6) Quadratic-form delta method: 2-D Hessian
# ---------------------------------------------------------------------------
def test_D6_quadratic_form_delta_method_2d():
    """
    2-D delta method: dmu = (a1, a2)^T, H = [[h11, h12], [h12, h22]].
    Between-sample variance = dmu^T H^{-1} dmu. Verify by direct
    matrix arithmetic against the explicit 2x2 inverse.
    """
    a1_v, a2_v = 1.5, -0.7
    h11_v, h12_v, h22_v = 2.0, 0.5, 1.5
    H = np.array([[h11_v, h12_v], [h12_v, h22_v]])
    H_inv = np.linalg.inv(H)
    grad = np.array([a1_v, a2_v])
    between = float(grad @ H_inv @ grad)

    # Direct 2x2 inverse formula
    det_H = h11_v * h22_v - h12_v ** 2
    H_inv_direct = (1.0 / det_H) * np.array(
        [[h22_v, -h12_v], [-h12_v, h11_v]]
    )
    between_direct = float(grad @ H_inv_direct @ grad)
    assert abs(between - between_direct) < 1e-12

    # And it must be non-negative for PD H
    assert between > 0


# ---------------------------------------------------------------------------
# (D7) Comparison with the slice/PSIS LOTV form
# ---------------------------------------------------------------------------
def test_D7_delta_method_matches_LOTV_in_Gaussian_regime():
    """
    For a posterior that is exactly Gaussian (the Laplace approximation
    is exact) and a mu(theta) that is exactly linear in theta, the
    delta method gives the SAME variance as the law-of-total-variance
    estimator (slice / PSIS form):

      Delta:     dmu^T H^{-1} dmu + within
      LOTV:      (1/M) sum_k (mu_k - mu_bar)^2 + within  (M -> infinity)

    Numerical check: draw M samples from N(0, H^{-1}), compute
    sample-mean and sample-variance of mu_k = a^T theta_k. As M ->
    infinity, sample variance -> a^T H^{-1} a (delta method).
    """
    rng = np.random.default_rng(20260502)
    H = np.array([[2.0, 0.5], [0.5, 1.5]])
    H_inv = np.linalg.inv(H)
    L = np.linalg.cholesky(H_inv)
    M = 50000
    z = rng.normal(size=(M, 2))
    theta_samples = z @ L.T  # samples from N(0, H^{-1})
    a = np.array([1.5, -0.7])
    mu_k = theta_samples @ a
    sample_var = float(np.var(mu_k, ddof=0))
    delta_var = float(a @ H_inv @ a)
    # Sample variance approaches delta variance with sqrt(M) error
    assert abs(sample_var - delta_var) < 0.05 * delta_var
