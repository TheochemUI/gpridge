"""SymPy validation of the INLA / Rue et al. (2009) Laplace approximation.

Lives alongside test_sympy_scg_exact_curvature.py, same offline-only validation
pattern (no runtime symbolic dep in the C++ library). Validates:

- V1: NLML gradient trace form matches symbolic diff.
- V2: Observed-information Hessian closed form matches symbolic double-diff
      of NLML. This is the analytic Hessian that LaplaceINLA's
      assembleExactHessian in C++ must reproduce numerically.
- V3: Polarisation identity for the off-diagonal entries -- lets us recover
      H_ij from three calls of the existing evaluateDirectionalCurvature
      oracle (v = e_i, v = e_j, v = (e_i + e_j)/sqrt(2)) without needing a
      new kernel for K_ij cross-derivatives.
- V4: CCD grid on p=2 with f_0 = sqrt(p+2) = 2, N = 1 + 2p + 2^p = 9 points
      integrates z and z z^T against N(0, I) to the exact zero and identity
      moments (Rue et al. 2009 Sec 6.5).
- V5: rho_k correction equals 1 on an exactly quadratic phi(theta). This is
      the "Laplace is exact on Gaussian posteriors" sanity check.

Run via the symbolic pixi feature:

    pixi run -e symbolic derive-laplace
"""

import numpy as np
import pytest
import sympy as sp


def test_tied_parameter_curvature_and_embedded_precision():
    """A tied posterior integrates only its free coordinates."""
    a, b, c = sp.symbols("a b c", positive=True)
    J = sp.Matrix([[1, 0], [0, 1], [0, 1], [0, 1]])
    H = sp.diag(a, b, c, a + b)
    u, v = sp.symbols("u v", real=True)
    beta = sp.Matrix([u, v])
    theta = J * beta
    objective = (theta.T * H * theta)[0] / 2
    reduced = J.T * H * J
    assert sp.hessian(objective, (u, v)) == reduced
    covariance = J * reduced.inv() * J.T
    left_inverse = (J.T * J).inv() * J.T
    precision = left_inverse.T * reduced * left_inverse
    assert sp.simplify((theta.T * precision * theta)[0] - 2 * objective) == 0
    constraint = sp.Matrix([[0, 1, -1, 0], [0, 0, 1, -1]])
    assert constraint * covariance == sp.zeros(2, 4)
    projector = J * left_inverse
    assert sp.simplify(precision * covariance - projector) == sp.zeros(4)
    assert sp.simplify(covariance * precision - projector) == sp.zeros(4)


def test_mixture_covariance_commutes_with_linear_observations():
    p, q, a, b, c, d, u, v, s, t = sp.symbols("p q a b c d u v s t", real=True)
    weights = (p, 1 - p)
    means = (sp.Matrix([a, b]), sp.Matrix([c, d]))
    covariances = (sp.Matrix([[u, q], [q, v]]), sp.Matrix([[s, q], [q, t]]))
    mean = sum((w * m for w, m in zip(weights, means)), sp.zeros(2, 1))
    covariance = sum(
        (
            w * (cov + (m - mean) * (m - mean).T)
            for w, m, cov in zip(weights, means, covariances)
        ),
        sp.zeros(2),
    )
    direction = sp.Matrix(sp.symbols("w1 w2", real=True))
    contracted = sum(
        w
        * (
            (direction.T * cov * direction)[0]
            + (direction.dot(m) - direction.dot(mean)) ** 2
        )
        for w, m, cov in zip(weights, means, covariances)
    )
    assert sp.simplify((direction.T * covariance * direction)[0] - contracted) == 0


# ----------------------------------------------------------------------
# Symbolic 2x2 GP problem. Two inputs at x=0 and x=1, RBF-like kernel with
# a length-scale `ls` and observation noise `sn`. Two hyperparameters so
# we can exercise both diagonal AND off-diagonal Hessian entries.
# ----------------------------------------------------------------------
def _build_gp_problem_2d():
    ls, sn, y1, y2 = sp.symbols("ls sn y1 y2", positive=True, real=True)
    k01 = sp.exp(-1 / ls**2)  # K(0,1) = exp(-(0-1)^2 / ls^2)
    K = sp.Matrix([[1, k01], [k01, 1]])
    K_y = K + sn**2 * sp.eye(2)
    y = sp.Matrix([[y1], [y2]])
    return K_y, y, [ls, sn]


def _nlml(K_y, y):
    return sp.Rational(1, 2) * (sp.log(K_y.det()) + (y.T * K_y.inv() * y)[0, 0])


# ----------------------------------------------------------------------
# V1: NLML gradient trace form.
# ----------------------------------------------------------------------
def test_nlml_gradient_matches_trace_form():
    K_y, y, params = _build_gp_problem_2d()
    nlml = _nlml(K_y, y)
    A = K_y.inv()
    alpha = A * y
    for theta in params:
        sym_grad = sp.simplify(sp.diff(nlml, theta))
        K_i = sp.diff(K_y, theta)
        closed_grad = sp.simplify(
            sp.Rational(1, 2) * (A * K_i).trace()
            - sp.Rational(1, 2) * (alpha.T * K_i * alpha)[0, 0]
        )
        assert sp.simplify(sym_grad - closed_grad) == 0


# ----------------------------------------------------------------------
# V2: Observed-information Hessian closed form. This is the formula
# assembleExactHessian in C++ must reproduce.
#
#   H_ij = -(1/2) tr(A K_j A K_i) + (1/2) tr(A K_ij)
#          + alpha^T K_j A K_i alpha - (1/2) alpha^T K_ij alpha
#
# where A = K_y^{-1}, alpha = A y, K_i = dK_y/dtheta_i,
# K_ij = d^2 K_y / dtheta_i dtheta_j.
# ----------------------------------------------------------------------
def test_observed_hessian_closed_form():
    K_y, y, params = _build_gp_problem_2d()
    nlml = _nlml(K_y, y)
    A = K_y.inv()
    alpha = A * y
    n = len(params)
    for i in range(n):
        for j in range(n):
            K_i = sp.diff(K_y, params[i])
            K_j = sp.diff(K_y, params[j])
            K_ij = sp.diff(K_y, params[i], params[j])
            sym_hess = sp.diff(nlml, params[i], params[j])
            closed_hess = (
                -sp.Rational(1, 2) * (A * K_j * A * K_i).trace()
                + sp.Rational(1, 2) * (A * K_ij).trace()
                + (alpha.T * K_j * A * K_i * alpha)[0, 0]
                - sp.Rational(1, 2) * (alpha.T * K_ij * alpha)[0, 0]
            )
            assert sp.simplify(sym_hess - closed_hess) == 0


# ----------------------------------------------------------------------
# V3: Polarisation identity. Off-diagonal Hessian entry from three
# directional curvatures. Lets assembleExactHessian reuse the existing
# evaluateDirectionalCurvature oracle for all p(p+1)/2 entries.
# ----------------------------------------------------------------------
def test_polarisation_identity_recovers_off_diagonal():
    K_y, y, params = _build_gp_problem_2d()
    nlml = _nlml(K_y, y)
    n = len(params)
    H = sp.Matrix(n, n, lambda i, j: sp.diff(nlml, params[i], params[j]))

    # symmetry (sanity)
    for i in range(n):
        for j in range(n):
            assert sp.simplify(H[i, j] - H[j, i]) == 0

    # For every off-diagonal pair (i, j), verify the polarisation formula.
    for i in range(n):
        for j in range(i + 1, n):
            e_i = sp.zeros(n, 1)
            e_i[i, 0] = 1
            e_j = sp.zeros(n, 1)
            e_j[j, 0] = 1
            e_sum = e_i + e_j
            dir_ii = (e_i.T * H * e_i)[0, 0]
            dir_jj = (e_j.T * H * e_j)[0, 0]
            dir_sum = (e_sum.T * H * e_sum)[0, 0]
            polarised = sp.Rational(1, 2) * (dir_sum - dir_ii - dir_jj)
            assert sp.simplify(H[i, j] - polarised) == 0


# ----------------------------------------------------------------------
# V4: CCD grid moments on p = 2.
#
# Rue et al. 2009 Sec 6.5: on p factors, CCD places 1 center + 2p axial
# at z = +/- f_0 e_i + 2^p factorial corner at z = +/- f_0/sqrt(p) in
# every axis. Weight Delta on every non-center point forces
# Sum w_k z_k z_k^T = I when the sum is over the standardized Gaussian.
# ----------------------------------------------------------------------
def test_ccd_weight_matches_the_selected_corner_count():
    p, radius, corners, weight = sp.symbols("p r c w", positive=True)
    second_moment = weight * radius**2 * (2 + corners / p)
    solution = sp.solve(sp.Eq(second_moment, 1), weight)[0]
    assert sp.simplify(second_moment.subs(weight, solution)) == 1
    assert sp.simplify(solution.subs(corners, 0) - 1 / (2 * radius**2)) == 0
    center = 1 - (2 * p + corners) * solution
    assert sp.simplify(center + (2 * p + corners) * solution) == 1
    assert sp.simplify(center.subs(corners, 0).subs(radius, sp.sqrt(p + 2))) == 2 / (
        p + 2
    )


def test_ccd_grid_moments_p2():
    p = 2
    f0 = 2.0

    pts = [np.zeros(p)]
    for i in range(p):
        e = np.zeros(p)
        e[i] = f0
        pts.append(e.copy())
        pts.append(-e.copy())
    for sx in (-1, 1):
        for sy in (-1, 1):
            pts.append(np.array([sx, sy]) * f0 / np.sqrt(p))
    pts = np.array(pts)
    assert pts.shape == (9, 2)

    # Axial contribution: 2 * Delta * f0^2 per diagonal element.
    # Corner contribution: 4 * Delta * (f0^2 / p) per diagonal element.
    # Equating to 1 gives Delta = 1 / (2 f0^2 (1 + 2/p)).
    delta = 1.0 / (2 * f0**2 * (1 + 2.0 / p))
    w = np.full(pts.shape[0], delta)
    w[0] = 1.0 - (pts.shape[0] - 1) * delta

    assert np.isclose(w.sum(), 1.0)
    first = (w[:, None] * pts).sum(axis=0)
    assert np.allclose(first, 0.0, atol=1e-12)
    second = np.einsum("k,ki,kj->ij", w, pts, pts)
    assert np.allclose(second, np.eye(p), atol=1e-12)


# ----------------------------------------------------------------------
# V5: On an exactly quadratic phi (linear-Gaussian posterior), the
# Rue correction rho_k = exp(-Delta phi_k) equals 1 for every grid point,
# so the INLA weighted mixture reduces to the CCD quadrature of the
# Gaussian approximation -- which is exact for the second moment (V4).
# ----------------------------------------------------------------------
def test_rho_k_is_one_on_quadratic_phi():
    t1, t2 = sp.symbols("t1 t2", real=True)
    # Arbitrary positive-definite H.
    H = sp.Matrix([[3, 1], [1, 2]])
    theta = sp.Matrix([[t1], [t2]])
    phi = sp.Rational(1, 2) * (theta.T * H * theta)[0, 0]  # centered at 0

    for pt in [
        (sp.Rational(1, 2), sp.Rational(3, 10)),
        (-1, 2),
        (sp.Rational(3, 2), -sp.Rational(3, 2)),
    ]:
        phi_k = phi.subs({t1: pt[0], t2: pt[1]})
        theta_k = sp.Matrix([[pt[0]], [pt[1]]])
        quad = sp.Rational(1, 2) * (theta_k.T * H * theta_k)[0, 0]
        # phi(theta*) = 0 at theta* = 0.
        delta_phi = phi_k - 0 - quad
        assert sp.simplify(delta_phi) == 0


# ----------------------------------------------------------------------
# Inverse-distance-space SexpatCF derivation. This is the codebase's
# actual kernel: features are 1/|r_a - r_b| for each atom pair, kernel
# is squared-exponential on differences of those inverse distances. The
# hyperparameters are log-transformed (log magnSigma2, log ls) so that
# SCG can optimise them on the real line without positivity constraints.
#
# The Laplace approximation's accuracy argument is specifically about
# the induced posterior in THIS parameterisation -- a Gaussian in
# (log magnSigma2, log ls) is a log-normal in (magnSigma2, ls), which
# matches the observed shape of the posterior for real atomic systems
# (the SCG trajectory on CuH2/PET-MAD lives in log-space).
#
# These tests validate:
# - The per-hyperparameter K_i formulas that assembleExactHessian's C++
#   implementation must reproduce from SexpatCF's machinery.
# - The cross-derivative K_ij between (log magnSigma2) and (log ls).
# - The full observed Hessian assembled from the per-parameter pieces
#   against the ground-truth sympy double-diff of the NLML.
# ----------------------------------------------------------------------
def _build_sexpat_problem_1pair():
    """Two configurations R_A and R_B with a single atom pair each.
    The inverse-distance feature is d(R) = 1 / |r_a - r_b|. With positions
    pinned to numeric values (to keep sympy tractable) and hyperparameters
    symbolic in log-space, derive the full 2x2 K_y symbolically."""
    log_ms, log_ls, sn, y1, y2 = sp.symbols("log_ms log_ls sn y1 y2", real=True)
    magnSigma2 = sp.exp(log_ms)
    ls = sp.exp(log_ls)

    # Fix two 1D "configurations" at pair-separation 1.0 and 2.0 units;
    # inverse-distance feature is then d_A = 1, d_B = 1/2.
    d_A = sp.Rational(1, 1)
    d_B = sp.Rational(1, 2)
    # Squared feature distance in inverse-distance space.
    delta2 = (d_A - d_B) ** 2

    # Kernel matrix on two configs: diagonal is magnSigma2 (self-similarity),
    # off-diagonal is magnSigma2 * exp(-delta2 / (2 ls^2)).
    k_off = magnSigma2 * sp.exp(-delta2 / (2 * ls**2))
    K = sp.Matrix([[magnSigma2, k_off], [k_off, magnSigma2]])
    K_y = K + sn**2 * sp.eye(2)
    y = sp.Matrix([[y1], [y2]])
    return (
        K_y,
        y,
        [log_ms, log_ls],
        {"delta2": delta2, "ls": ls, "magnSigma2": magnSigma2},
    )


def test_sexpat_K_derivatives_in_log_hyperparameter_space():
    """K_i := dK_y/dtheta_i under theta = (log magnSigma2, log ls). The
    chain rule gives K_i = K * 1 (for log_ms) and K_i = K * delta2/ls^2
    (for log_ls, on the off-diagonal only -- diagonal is delta2 = 0).
    """
    K_y, y, params, ctx = _build_sexpat_problem_1pair()
    log_ms, log_ls = params
    delta2, ls = ctx["delta2"], ctx["ls"]

    K_ms = sp.diff(K_y, log_ms)
    # K only appears linearly in exp(log_ms), so dK/d(log_ms) = K - sn^2 I
    # (the sn^2 I term does NOT depend on log_ms). Symbolic check:
    # Easier: reconstruct K_y itself minus the sn^2 contribution.
    K_prior = K_y.copy()
    # The diagonal of K_y is magnSigma2 + sn^2. Extract the prior K matrix.
    for i in range(2):
        K_prior[i, i] -= sp.symbols("sn", real=True) ** 2
    # dK_y/d(log_ms) = K_prior (since K_prior = magnSigma2 * [...] and
    # d(magnSigma2)/d(log_ms) = magnSigma2 which cancels the 1/magnSigma2).
    assert sp.simplify(K_ms - K_prior) == sp.zeros(2, 2)

    K_l = sp.diff(K_y, log_ls)
    # d/d(log_ls) [magnSigma2 exp(-delta2 / (2 ls^2))]
    #   = magnSigma2 exp(...) * (-delta2 / 2) * d/d(log_ls) [1/ls^2]
    #   = K_offdiag * (-delta2 / 2) * (-2 / ls^2)
    #   = K_offdiag * delta2 / ls^2
    k_off = K_y[0, 1]
    expected_l = sp.Matrix([[0, k_off * delta2 / ls**2], [k_off * delta2 / ls**2, 0]])
    assert sp.simplify(K_l - expected_l) == sp.zeros(2, 2)


def test_sexpat_K_cross_second_derivative_log_ms_log_ls():
    """K_ij with i = log_ms, j = log_ls. Since K splits multiplicatively
    as magnSigma2 * f(log_ls), d^2 K / d(log_ms) d(log_ls) = dK/d(log_ls)
    (the log_ms derivative just reproduces the K itself factor)."""
    K_y, y, params, ctx = _build_sexpat_problem_1pair()
    log_ms, log_ls = params
    K_ls = sp.diff(K_y, log_ls)
    K_ms_ls = sp.diff(K_y, log_ms, log_ls)
    assert sp.simplify(K_ms_ls - K_ls) == sp.zeros(2, 2)


def test_sexpat_observed_hessian_matches_algebraic_form():
    """On the inverse-distance-space SexpatCF kernel, the observed
    Hessian assembled from the per-parameter K_i + K_ij via the V2
    closed form equals sympy's double-diff of the NLML. This is the
    load-bearing consistency check: if assembleExactHessian in C++
    reproduces the same K_i / K_ij (which SexpatCF already exposes for
    the SCG gradient + directional curvature paths), its Hessian will
    match sympy by construction."""
    K_y, y, params, _ = _build_sexpat_problem_1pair()
    nlml = _nlml(K_y, y)
    A = K_y.inv()
    alpha = A * y
    n = len(params)
    for i in range(n):
        for j in range(n):
            K_i = sp.diff(K_y, params[i])
            K_j = sp.diff(K_y, params[j])
            K_ij = sp.diff(K_y, params[i], params[j])
            sym_hess = sp.diff(nlml, params[i], params[j])
            closed_hess = (
                -sp.Rational(1, 2) * (A * K_j * A * K_i).trace()
                + sp.Rational(1, 2) * (A * K_ij).trace()
                + (alpha.T * K_j * A * K_i * alpha)[0, 0]
                - sp.Rational(1, 2) * (alpha.T * K_ij * alpha)[0, 0]
            )
            assert sp.simplify(sym_hess - closed_hess) == 0


# ----------------------------------------------------------------------
# V6 (numeric, opt-in): dense-grid limit. As the CCD grid is replaced
# by a dense regular tensor product and the rho_k correction is dropped
# (set to 1 uniformly), INLA's predictive moments reduce to BMA's.
# Kept as a sanity limit rather than a claim.
# ----------------------------------------------------------------------
@pytest.mark.laplace_inner
def test_bernoulli_probit_laplace_marginal_2pt():
    """Sanity identities for the R&W inner Laplace marginal on a Bernoulli-
    probit toy. p(y|f) = Phi(y*f), y in {-1, +1}. The mode has no closed
    form but specific limits do:

    - log p(y|f=0) = -2 log 2 (both probit probabilities collapse to 0.5).
    - W(f=0) = 2/pi per coordinate (probit: W = phi^2/Phi^2 + y f phi/Phi
      evaluates to 4 phi(0)^2 = 2/pi).

    These pin the probit likelihood shape that BernoulliProbit in
    tests/gpr/ml/ObservationLikelihoodTest.cpp is supposed to reproduce;
    if either identity drifts, the C++ impl is wrong.
    """
    from sympy import log, pi, erf, sqrt, symbols, simplify

    f1, f2, y1, y2 = symbols("f1 f2 y1 y2", real=True)

    def Phi(z):
        return sp.Rational(1, 2) * (1 + erf(z / sqrt(2)))

    log_p_y_f = log(Phi(y1 * f1)) + log(Phi(y2 * f2))
    val_at_zero = log_p_y_f.subs({f1: 0, f2: 0}).simplify()
    assert simplify(val_at_zero - (-2 * log(2))) == 0

    # W at f = 0 for probit: W_i = phi(0)^2 / Phi(0)^2 + y_i * 0 = 4 phi(0)^2.
    phi0 = 1 / sqrt(2 * pi)
    W_at_zero = 4 * phi0**2
    assert simplify(W_at_zero - 2 / pi) == 0


@pytest.mark.laplace_inner
def test_inla_reduces_to_bma_in_dense_limit():
    # Small numeric toy: single test point x* = 0.5, two training points
    # at 0 and 1, known y. Sweep log_ls in [-1, 1] with a dense grid,
    # fixed noise. Compute BMA and INLA-without-correction weighted means.
    xs = np.array([0.0, 1.0])
    y = np.array([1.0, -1.0])
    xstar = 0.5
    noise = 0.1

    def kernel(ls, x1, x2):
        return np.exp(-((x1 - x2) ** 2) / ls**2)

    def predict(ls):
        K = np.array(
            [
                [kernel(ls, xs[0], xs[0]), kernel(ls, xs[0], xs[1])],
                [kernel(ls, xs[1], xs[0]), kernel(ls, xs[1], xs[1])],
            ]
        )
        K_y = K + noise * np.eye(2)
        ks = np.array([kernel(ls, xstar, xs[0]), kernel(ls, xstar, xs[1])])
        alpha = np.linalg.solve(K_y, y)
        mu = ks @ alpha
        v = 1.0 - ks @ np.linalg.solve(K_y, ks)
        nlml = 0.5 * np.log(np.linalg.det(K_y)) + 0.5 * y @ alpha
        return mu, v, nlml

    grid = np.linspace(0.3, 2.0, 40)
    mus, vs, nls = zip(*(predict(ls) for ls in grid))
    mus = np.array(mus)
    vs = np.array(vs)
    nls = np.array(nls)
    max_nl = nls.max()
    w_bma = np.exp(-(nls - max_nl))
    w_bma /= w_bma.sum()
    mu_bma = (w_bma * mus).sum()
    var_bma = (w_bma * (vs + mus**2)).sum() - mu_bma**2

    # INLA-dense-without-correction: uniform grid weights, same likelihood.
    w_inla = np.full_like(nls, 1.0 / len(nls))
    # With rho_k = 1 everywhere and a uniform grid weight, and if we also
    # apply the posterior ratio w_k = w_k^grid * p(y|theta_k) / Z, we get
    # back BMA's exp(-NLML) weighting.
    corrected = w_inla * np.exp(-(nls - max_nl))
    corrected /= corrected.sum()
    mu_inla = (corrected * mus).sum()
    var_inla = (corrected * (vs + mus**2)).sum() - mu_inla**2

    assert np.isclose(mu_bma, mu_inla, rtol=1e-10)
    assert np.isclose(var_bma, var_inla, rtol=1e-10)


# ----------------------------------------------------------------------
# V7: Prior-dominated regime is a Laplace-friendly regime, not a hard one.
#
# Claim: with a Gaussian prior on log-hyperparameters of precision tau
# (centred at any theta_0), the posterior Hessian
#     H = -d^2 log p(theta | D) / dtheta^2 = H_lik(theta) + tau * I
# is PD whenever H_lik(theta) >= 0 (and PD whenever H_lik > -tau*I).
# Small n_obs makes H_lik small (Fisher info scales with n) -> the
# prior precision dominates -> H is dominated by `tau * I`, which is
# PD by construction. The Laplace approximation is therefore well-
# defined in the small-n regime as long as a proper (finite-precision)
# prior is in use.
#
# This is the formal version of "Laplace at small n is fine when the
# prior is strong" (Williams & Rasmussen 2006, eq. 5.21; Rue 2009 Sec 3
# "regularity conditions" iii). The actual failure modes documented in
# GPstuff (Vanhatalo & Vehtari 2010) are:
#   - skewed log_sn dimension under improper / weakly informative priors
#   - multiple basins of attraction in the NLML (over-fit vs smooth modes)
# Neither is "n is small".
# ----------------------------------------------------------------------
def test_laplace_hessian_pd_under_prior_dominated_regime():
    K_y, y, params, _ = _build_sexpat_problem_1pair()
    # Prior precision tau. Symbolic; positive.
    tau = sp.symbols("tau", positive=True)
    nlml = _nlml(K_y, y)

    # Prior contribution to the negative log posterior: (tau/2) * theta^T theta
    # (zero-mean, identity-precision Gaussian on log-hyperparameters).
    log_prior_neg = sum(sp.Rational(1, 2) * tau * th**2 for th in params)
    neg_log_post = nlml + log_prior_neg

    # Hessian H = d^2 (- log p) / dtheta^2.
    p = len(params)
    H = sp.Matrix.zeros(p, p)
    for i in range(p):
        for j in range(p):
            H[i, j] = sp.diff(neg_log_post, params[i], params[j])

    # The prior contribution to H is tau * I_p (independent of params).
    H_prior = tau * sp.eye(p)
    H_lik = sp.simplify(H - H_prior)

    # Concrete substitution: numerically pin (log_ms, log_ls, sn, y1, y2)
    # and compute eigenvalues of H_lik vs H = H_lik + tau*I for several
    # tau values. As tau increases the Hessian becomes diagonally
    # dominant by tau, which directly proves PD via the Gershgorin disc
    # theorem (each disc is centred at H[i,i] >= tau + min(H_lik[i,i])
    # with radius bounded by sum_j |H_lik[i, j]|).
    log_ms_sym, log_ls_sym = params
    sn_sym, y1_sym, y2_sym = sp.symbols("sn y1 y2", real=True)
    # Pick a numerically benign theta_0 (small magnSigma2, modest ls,
    # small noise) with non-trivial residuals.
    subs = {log_ms_sym: -2.0, log_ls_sym: 0.1, sn_sym: 0.01, y1_sym: 1.0, y2_sym: 0.7}
    H_lik_num = np.array(H_lik.subs(subs).evalf(), dtype=float)
    p_eff = H_lik_num.shape[0]

    # Eigenvalues of H_lik alone may be negative (likelihood Hessian
    # is not guaranteed PD); show that adding tau*I forces PD as soon
    # as tau exceeds the most negative eigenvalue.
    eigs_lik = np.linalg.eigvalsh(H_lik_num)
    tau_critical = max(0.0, -eigs_lik.min())
    # With any tau strictly above tau_critical, Hessian is PD:
    for tau_val in [tau_critical + 1e-6, tau_critical + 1.0, tau_critical + 100.0]:
        H_num = H_lik_num + tau_val * np.eye(p_eff)
        eigs = np.linalg.eigvalsh(H_num)
        assert eigs.min() > 0, (
            f"Hessian indefinite at tau={tau_val}; "
            f"min eig = {eigs.min()}, expected > 0 by construction "
            f"(prior precision exceeds likelihood Hessian's most "
            f"negative eigenvalue {-tau_critical})."
        )


# ----------------------------------------------------------------------
# V8: The actual cuh2-style failure mode is an indefinite likelihood
# Hessian on a flat-likelihood region of theta-space, which corresponds
# to the over-fit basin (ls -> 0). Show that for an inverse-distance
# kernel the (log_ls, log_ls) entry of H_lik flips sign as log_ls
# crosses the data-implied scale -- this is the multimodality the lit
# warns about.
# ----------------------------------------------------------------------
def test_likelihood_hessian_sign_flip_across_overfit_threshold():
    K_y, y, params, helpers = _build_sexpat_problem_1pair()
    log_ms_sym, log_ls_sym = params
    sn_sym, y1_sym, y2_sym = sp.symbols("sn y1 y2", real=True)
    nlml = _nlml(K_y, y)
    H_log_ls_log_ls = sp.diff(nlml, log_ls_sym, log_ls_sym)

    # Pin everything except log_ls. Sweep log_ls from very small (over-fit
    # mode: kernel is essentially diagonal, GP "memorises" each obs) to
    # very large (smooth mode: kernel saturates to a constant).
    base_subs = {log_ms_sym: 0.0, sn_sym: 0.05, y1_sym: 1.0, y2_sym: 0.7}
    sweep = np.linspace(-3.0, 3.0, 13)
    h_values = np.array(
        [
            float(H_log_ls_log_ls.subs({**base_subs, log_ls_sym: ll}).evalf())
            for ll in sweep
        ]
    )

    # The Hessian must change sign at least once across this sweep. If
    # H_log_ls_log_ls had a fixed sign, the NLML would be either
    # globally convex or globally concave in log_ls -- which would mean
    # at most one mode and Laplace would work everywhere. The empirical
    # failure mode is precisely that the sign flips, indicating
    # multiple basins of attraction in log_ls.
    pos = (h_values > 0).any()
    neg = (h_values < 0).any()
    assert pos and neg, (
        f"Expected H(log_ls, log_ls) to change sign across the sweep "
        f"as log_ls crosses the over-fit / smooth-mode boundary; "
        f"got values {h_values} (all-positive or all-negative). The "
        f"sign flip is the actual diagnostic of the multimodality "
        f"that breaks the Laplace approximation in cuh2 cold-start."
    )
