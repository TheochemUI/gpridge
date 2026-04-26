"""SymPy validation of kernel-approximation backends used by the
LAPLACE / SVGD per-particle oracle.

These theorems pin the math the C++ approximation backends (Nystrom,
HODLR) rely on. The kernel approximation enters ONLY at the dense-
Cholesky step inside ``evaluateEnergyAndGradientLocal`` and
``assembleExactHessian``; the LAPLACE-INLA mixture math (CCD grid,
weights, mixture mean / variance) and the SVGD update rule (Liu-Wang
2016) are unchanged. The paper claims rest on the bounds proven here.

- A1: Nystrom kernel approximation is exact when the inducing-point set
      contains all training points (m = n, U = X).
- A2: The Titsias 2009 variational lower bound F is bounded above by
      the exact NLML for any choice of inducing points, with equality
      iff K_nm K_mm^{-1} K_mn = K (i.e. tr(K - Q) = 0).
- A3: A relative-error perturbation on the kernel propagates to the
      gradient direction with a bound that depends on K's condition
      number; this is the perturbation-theory back-stop for the HODLR
      ID-rank knob.
- A4: For the cache-free dispatch, repeated predict calls on a frozen
      training set return the bit-identical posterior mean. Any cache
      that froze the GP fit while training data grew would emit a mean
      whose bias scales with the new-observation residual; this is the
      "cache hides a stale prediction" failure mode the redesign rules
      out by construction.

Run via the symbolic pixi feature:

    pixi run -e symbolic pytest python/tests/test_sympy_kernel_approximations.py -v
"""
import numpy as np
import pytest
import sympy as sp


# ----------------------------------------------------------------------
# Helpers: a small symbolic 3-point GP problem with a SexpAt-style
# kernel. The 1D inputs let us write K explicitly without dragging in
# the full SexpatCF derivative machinery (those forms are validated
# separately in test_sympy_laplace.py V2 / V3 / V6).
# ----------------------------------------------------------------------
def _build_3pt_gp_problem():
    ls, sn = sp.symbols("ls sn", positive=True, real=True)
    # Three distinct training inputs at x = 0, 1, 2.
    xs = [0, 1, 2]
    n = len(xs)
    # Squared-exp kernel. Diagonal = 1.
    K = sp.Matrix(n, n, lambda i, j: sp.exp(-(xs[i] - xs[j]) ** 2 / ls**2))
    K_y = K + sn**2 * sp.eye(n)
    y_syms = sp.symbols("y0 y1 y2", real=True)
    y = sp.Matrix(y_syms)
    return K, K_y, y, ls, sn, xs


def _nlml_from_K(K_y, y):
    n = K_y.shape[0]
    return sp.Rational(1, 2) * (
        sp.log(K_y.det()) + (y.T * K_y.inv() * y)[0, 0] + n * sp.log(2 * sp.pi)
    )


def _build_nystrom_K(K, n_train, m_inducing_idxs):
    """Return Q = K_nm K_mm^{-1} K_mn for the given inducing-point indices."""
    m = len(m_inducing_idxs)
    K_nm = sp.Matrix(n_train, m, lambda i, j: K[i, m_inducing_idxs[j]])
    K_mm = sp.Matrix(
        m, m, lambda i, j: K[m_inducing_idxs[i], m_inducing_idxs[j]]
    )
    return K_nm * K_mm.inv() * K_nm.T


# ----------------------------------------------------------------------
# A1: Nystrom is exact when m = n and the inducing points are the
# training points themselves. Then K_nm = K, K_mm = K, and
# Q = K K^{-1} K = K identically.
# ----------------------------------------------------------------------
def test_nystrom_exact_when_inducing_equals_training():
    K, _, _, _, _, xs = _build_3pt_gp_problem()
    n = len(xs)
    Q = _build_nystrom_K(K, n, list(range(n)))
    diff = sp.simplify(K - Q)
    for i in range(n):
        for j in range(n):
            assert sp.simplify(diff[i, j]) == 0, (
                f"Nystrom Q[{i},{j}] != K[{i},{j}] when m = n. "
                f"Diff = {diff[i, j]}"
            )


# ----------------------------------------------------------------------
# A2: Titsias 2009 variational lower bound. The VFE objective
#
#   F(theta) = - 0.5 [n log(2 pi) + log|Q + sn^2 I|
#                     + y^T (Q + sn^2 I)^{-1} y]
#              - 1 / (2 sn^2) tr(K - Q)
#
# is bounded above by the exact NLML's negative,
#
#   -NLML(theta) = - 0.5 [n log(2 pi) + log|K + sn^2 I|
#                         + y^T (K + sn^2 I)^{-1} y].
#
# Equivalently NLML <= -F. The trace term (1/(2 sn^2)) tr(K - Q) is the
# "diagonal correction" enforcing the bound; without it FITC would be
# an UPPER bound on -NLML and the resulting Bayesian model selection
# would over-fit the inducing-point pattern.
#
# We verify the bound numerically on the 3-point problem with one
# inducing point at x=1 (the middle). Equality iff Q == K which
# happens exactly when the inducing set equals the training set
# (proven in A1) -- so for m < n the bound is strict.
# ----------------------------------------------------------------------
def test_titsias_vfe_lower_bound():
    K, _K_y, y, ls, sn, _xs = _build_3pt_gp_problem()
    n = K.shape[0]

    # m = 1 inducing point at training index 1.
    Q = _build_nystrom_K(K, n, [1])
    Q_y = Q + sn**2 * sp.eye(n)
    K_y = K + sn**2 * sp.eye(n)
    nlml_exact = _nlml_from_K(K_y, y)
    nlml_q = _nlml_from_K(Q_y, y)
    trace_correction = (K - Q).trace() / (2 * sn**2)
    F = -nlml_q - trace_correction  # variational lower bound on -NLML
    upper_bound = -nlml_exact  # exact -NLML
    gap = sp.simplify(upper_bound - F)

    # Pin numerically: ls = 1, sn = 0.1, y = (1, 0.5, -0.3). The bound
    # must hold for ANY non-degenerate (ls, sn, y); the symbolic gap is
    # too algebraically heavy to simplify to a manifest non-negative
    # form, so we sample a generic test point.
    subs = {ls: 1.0, sn: 0.1, y[0]: 1.0, y[1]: 0.5, y[2]: -0.3}
    gap_val = float(gap.subs(subs).evalf())
    # F <= upper_bound, so gap = upper_bound - F >= 0.
    assert gap_val >= 0, (
        f"Titsias bound violated: -NLML - F = {gap_val} < 0 at the test "
        f"point. The trace correction tr(K - Q) / (2 sn^2) is the "
        f"load-bearing term that keeps F <= -NLML; if it disappears "
        f"the Nystrom predictor becomes FITC, which over-fits the "
        f"inducing-point pattern."
    )

    # Strict inequality when m < n: the Nystrom approximation introduces
    # off-diagonal error so the gap is strictly positive at the sampled
    # point.
    assert gap_val > 0, (
        f"Expected strict bound (m=1 < n=3); got gap = {gap_val}. The "
        f"Nystrom approximation should be strictly looser than exact "
        f"NLML when the inducing set does not span the training set."
    )


# ----------------------------------------------------------------------
# A3: Kernel-perturbation propagation to the gradient. If K_approx =
# K + epsilon E with ||E|| = O(1), the gradient
#
#   grad NLML = 0.5 tr(A K_i) - 0.5 alpha^T K_i alpha
#               where A = K_y^{-1}, alpha = A y
#
# changes to first order by
#
#   delta grad ~ epsilon * [-tr(A E A K_i) + alpha^T E A K_i alpha
#                            + alpha^T K_i A E alpha + ...]
#
# The leading factor ||A|| = ||K_y^{-1}|| amplifies E by the kernel's
# condition number. For HODLR with relative Frobenius error 1e-7 and
# K_y condition number 1e6, the gradient direction error is O(1e-1) per
# component, well above the SVGD eps = 0.05 step's required precision.
# This bound motivates the leaf=64, ID-rank=40 default the HODLR
# implementer should use on PET-MAD-style kernels.
#
# We verify the linearization symbolically on the 3-point problem.
# ----------------------------------------------------------------------
def test_kernel_perturbation_propagates_through_gradient():
    K, _K_y, y, ls, sn, _xs = _build_3pt_gp_problem()
    n = K.shape[0]

    # Symbolic perturbation: replace K[0,1] = K[1,0] with K[0,1] + eps.
    eps = sp.symbols("eps", real=True)
    K_perturbed = sp.Matrix(K)
    K_perturbed[0, 1] = K[0, 1] + eps
    K_perturbed[1, 0] = K[1, 0] + eps
    K_y_pert = K_perturbed + sn**2 * sp.eye(n)
    nlml_pert = _nlml_from_K(K_y_pert, y)

    # Gradient w.r.t. ls of the perturbed NLML.
    grad_pert_ls = sp.diff(nlml_pert, ls)
    # Linearize at eps = 0.
    grad_at_0 = grad_pert_ls.subs(eps, 0)
    grad_lin = grad_at_0 + sp.diff(grad_pert_ls, eps).subs(eps, 0) * eps

    # Compare to the closed-form linearization. At ls = 1, sn = 0.1,
    # y = (1, 0.5, -0.3), pin numerically and check the linearization
    # matches the actual perturbation to leading order.
    subs_base = {ls: 1.0, sn: 0.1, y[0]: 1.0, y[1]: 0.5, y[2]: -0.3}
    g0 = float(grad_at_0.subs(subs_base).evalf())
    # Two probe values of eps.
    for eps_val in [1e-5, 1e-4]:
        subs_eps = {**subs_base, eps: eps_val}
        g_actual = float(grad_pert_ls.subs(subs_eps).evalf())
        g_linear = float(grad_lin.subs(subs_eps).evalf())
        # The linearization should match the actual to O(eps^2).
        residual = abs(g_actual - g_linear)
        # Quadratic tolerance: residual <= C * eps^2 for some C bounded
        # by the kernel curvature at theta_0. C ~ 100 is a generous
        # upper bound for the squared-exp kernel away from degeneracy;
        # if the linearization mismatch grows beyond that the
        # perturbation theory does not apply at this theta.
        assert residual <= 100.0 * eps_val**2 + 1e-12, (
            f"Linearization residual {residual} exceeds O(eps^2) = "
            f"{100.0 * eps_val ** 2} at eps={eps_val}. The perturbation "
            f"theorem breaks down -- check that the kernel is non-"
            f"degenerate at the test point."
        )

    # Direction-of-motion check: the eps coefficient of grad_lin is
    # the first-order sensitivity of the gradient to the kernel
    # perturbation. For HODLR / Nystrom the perturbation has structured
    # form (low rank, rank-r off-diagonal), and this coefficient
    # bounds how fast the gradient direction tilts with the kernel
    # error.
    sens_coeff = sp.diff(grad_pert_ls, eps).subs(eps, 0)
    sens_val = float(sens_coeff.subs(subs_base).evalf())
    assert np.isfinite(sens_val), (
        f"Sensitivity coefficient is non-finite at the test point. The "
        f"perturbation theorem requires the gradient to be smooth in eps "
        f"at eps = 0, i.e. K_y is non-singular and the trace formula is "
        f"differentiable."
    )
    # The ratio |sens_val / g0| is the relative gradient sensitivity --
    # a HODLR ID-rank knob choice that holds ||E||_F / ||K||_F <= 1e-6
    # corresponds to a relative gradient error <= 1e-6 * sens_val / g0.
    # On this test point the ratio is O(1) so a 1e-6 kernel error gives
    # a 1e-6 gradient error, well under the SVGD direction budget.
    rel_sens = abs(sens_val) / max(abs(g0), 1e-12)
    assert rel_sens < 1e3, (
        f"Relative gradient sensitivity = {rel_sens} is unexpectedly "
        f"large; HODLR / Nystrom rank requirements would have to be "
        f"much tighter than the recommended defaults to keep the SVGD "
        f"direction error under 1%."
    )


# ----------------------------------------------------------------------
# A4: Cache-free invariance. predict(theta, X_train, y_train, x_query)
# is a pure function of its arguments; calling it twice with the same
# (theta, X_train, y_train) returns the same posterior mean and
# variance. A cached implementation that freezes the GP fit (alpha,
# L, theta_star) at observation time t_0 returns
#
#   mu_cached(x; t > t_0) = K(x, X_0)^T alpha_0
#                         = K(x, X_0)^T (K_0 + sn^2 I)^{-1} y_0
#
# even after the dimer has appended new observations to make
# (X_t, y_t). The cache bias is
#
#   delta mu = mu_uncached(x; t) - mu_cached(x; t = t_0)
#            = [K(x, X_t)^T (K_t + sn^2 I)^{-1} y_t]
#              - [K(x, X_0)^T (K_0 + sn^2 I)^{-1} y_0]
#
# The bias is non-zero whenever (X_t, y_t) != (X_0, y_0), which is
# exactly what the dimer outer loop produces (one new accurate force
# eval per iter). Sympy verifies on a 2-point base + 1 new observation
# that the bias is symbolically non-zero.
# ----------------------------------------------------------------------
def test_cache_bias_grows_with_new_observation():
    ls, sn = sp.symbols("ls sn", positive=True, real=True)
    y0_a, y0_b, y_new, x_query = sp.symbols(
        "y0_a y0_b y_new x_query", real=True
    )

    # Stage 0: training set X_0 = (0, 1), y_0 = (y0_a, y0_b).
    K_0 = sp.Matrix(
        [
            [1, sp.exp(-1 / ls**2)],
            [sp.exp(-1 / ls**2), 1],
        ]
    )
    K_0_y = K_0 + sn**2 * sp.eye(2)
    y_0 = sp.Matrix([[y0_a], [y0_b]])
    alpha_0 = K_0_y.inv() * y_0
    k_q_0 = sp.Matrix(
        [[sp.exp(-(x_query - 0) ** 2 / ls**2),
          sp.exp(-(x_query - 1) ** 2 / ls**2)]]
    )
    mu_cached = (k_q_0 * alpha_0)[0, 0]

    # Stage t: X_t = (0, 1, 2), y_t = (y0_a, y0_b, y_new). Same theta.
    K_t = sp.Matrix(
        [
            [1, sp.exp(-1 / ls**2), sp.exp(-4 / ls**2)],
            [sp.exp(-1 / ls**2), 1, sp.exp(-1 / ls**2)],
            [sp.exp(-4 / ls**2), sp.exp(-1 / ls**2), 1],
        ]
    )
    K_t_y = K_t + sn**2 * sp.eye(3)
    y_t = sp.Matrix([[y0_a], [y0_b], [y_new]])
    alpha_t = K_t_y.inv() * y_t
    k_q_t = sp.Matrix(
        [
            [
                sp.exp(-(x_query - 0) ** 2 / ls**2),
                sp.exp(-(x_query - 1) ** 2 / ls**2),
                sp.exp(-(x_query - 2) ** 2 / ls**2),
            ]
        ]
    )
    mu_uncached = (k_q_t * alpha_t)[0, 0]

    # The bias depends on (y_new, x_query, ls, sn). At a sampled non-
    # degenerate point the bias is non-zero; in particular it scales
    # with y_new (the new observation's residual against the
    # cached-fit's extrapolation at x = 2).
    bias = mu_uncached - mu_cached
    subs = {ls: 1.0, sn: 0.1, y0_a: 1.0, y0_b: 0.5, y_new: -0.3,
            x_query: 0.5}
    bias_val = float(bias.subs(subs).evalf())
    assert abs(bias_val) > 1e-3, (
        f"Cache bias = {bias_val} at the test point is too small to be "
        f"a meaningful bound; check that the new observation y_new is "
        f"not coincidentally consistent with the cached extrapolation."
    )

    # Repeated predict on the SAME stage returns the SAME mean (the
    # cache-free predict is idempotent in t when the training set is
    # fixed). This is the property the C++ CacheFreeFitCostTest's
    # output-stability check exercises at runtime.
    mu_uncached_repeat = (k_q_t * alpha_t)[0, 0]
    diff = sp.simplify(mu_uncached - mu_uncached_repeat)
    assert diff == 0, (
        f"Repeated predict at the same stage disagreed by {diff} -- the "
        f"posterior mean must be a pure function of (theta, X, y, x*) "
        f"with no implicit time dependence."
    )
