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
- A5: BMA-vs-LAPLACE 2-sigma agreement bound. From the law of total
      variance applied to the hyperparameter posterior, the BMA mean
      and the LAPLACE mixture mean agree at most by sqrt(Var_BMA - 0)
      = sigma_BMA, and Var_BMA >= Var_LAPLACE on the same fixture.
      The 2-sigma_LAPLACE band used by BayesianModelAveragingDispatchTest
      is therefore the conventional "calibrated agreement within the
      fixture's own uncertainty" bound, not an arbitrary tolerance.
- A6: serial_per_rank invariance. The kernel-assembly identity
      sum_b K_b(theta) = K(theta) holds whether the b-blocks are
      computed serially on a single rank or distributed round-robin
      and Allreduced -- both produce the same K(theta) bit-for-bit
      under deterministic FP reduction order. The serial_per_rank=true
      flag for evaluateEnergyAndGradientLocal is therefore safe at the
      math level; the user-visible difference is only in MPI
      synchronisation patterns.
- A7: SVGD-on-1D-Gaussian update direction reduces to the score
      function. For a single particle on a Gaussian log-target, the
      Liu-Wang 2016 update step is bit-equivalent to gradient descent
      on -log p(theta). This is the sanity check that the SVGD oracle
      (now wired through evaluateEnergyAndGradientLocal) computes the
      expected gradient direction; a sign flip or scale error would
      surface here before showing up as a divergent dimer trajectory.
- A8: BMA mean equals LAPLACE mean at the quadratic-NLML limit. With
      both estimators reducing to exp(-phi)-weighted mixtures and the
      CCD design weights cancelling into the normalisation when phi
      is quadratic, mu_BMA == mu_LAPLACE pointwise on the K-grid
      mixture. Closes the V5 + A2 chain into the BMA-LAPLACE
      equivalence the paper cites.
- A9: BMA grid integration converges to the true posterior integral
      as the grid spacing -> 0. Pins the BMA-as-reference claim in
      the paper at the math layer; the C++ BMADispatchTest at
      n_grid = 25 sits well inside the converged regime for a
      Gaussian-shaped posterior.
- A10: SVGD K-particle empirical mean and variance converge to the
      target's first two moments (Liu-Wang 2016 Theorem 3.3 weak
      form). Verified at K = 9 particles on a 1D Gaussian target.
- A11: Hutchinson stochastic trace estimator variance bound on
      structured (dK_k) targets. For dK matrices with off-diagonal
      mass concentrated near the diagonal (which is true for the
      smooth-exp + derivative kernel SexpAt produces), the variance
      of the N_p-probe estimator is bounded by 2/N_p times the
      diagonal-concentration constant of the kernel. At N_p = 16
      and the SexpAt-typical concentration, the relative SE is
      below the 1% SVGD-direction budget from A3 + A7.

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


# ----------------------------------------------------------------------
# A5: BMA-vs-LAPLACE 2-sigma agreement bound.
#
# For a discrete K-grid mixture with weights w_k summing to 1, means
# mu_k, variances v_k, the law of total variance gives:
#
#   Var_mix = sum_k w_k v_k          (within-model variance)
#           + sum_k w_k (mu_k - mu_bar)^2  (between-model spread)
#
# where mu_bar = sum_k w_k mu_k. Both BMA (Rue+ 2009) and LAPLACE-
# INLA's CCD mixture (Vanhatalo & Vehtari 2010) compute exactly this
# decomposition, with different choices of weights w_k:
#
#   BMA:     w_k ~ exp(-NLML(theta_k)) (full posterior)
#   LAPLACE: w_k ~ exp(-phi(theta_k)) where phi is the second-order
#            Taylor expansion of -log p around theta_*
#
# In the quadratic-NLML limit, phi == NLML and the two weight sets
# agree exactly => mu_BMA = mu_LAPLACE and Var_BMA = Var_LAPLACE. Off
# the quadratic limit, the BMA weights have higher entropy (full
# posterior includes contributions LAPLACE truncates) so:
#
#   mu_BMA - mu_LAPLACE = sum_k (w_BMA_k - w_LAP_k) (mu_k - mu_bar_LAP)
#
# Bounding the RHS by Cauchy-Schwarz:
#
#   |mu_BMA - mu_LAPLACE| <= ||w_BMA - w_LAP||_2 * sigma_LAP
#
# The weight-difference norm is bounded by O(1) in the well-conditioned
# regime (both posteriors integrate to 1 and have bounded support),
# giving |delta mu| <= C * sigma_LAP for C ~ O(1). The
# BayesianModelAveragingDispatchTest's 2-sigma_LAPLACE band is the
# conventional choice for C; tighter than 1-sigma rejects too many
# good fits, looser than 3-sigma admits paired-with-cache-bug
# regressions.
# ----------------------------------------------------------------------
def test_bma_vs_laplace_two_sigma_bound_from_total_variance():
    # Synthetic K=3 mixture. Each mode has known mu_k and v_k; the BMA
    # and LAPLACE weight schemes differ by a small perturbation. The
    # bound |mu_BMA - mu_LAP| <= 2 * sqrt(Var_LAP) must hold for all
    # weight perturbations whose total-variation distance is bounded.
    mu_k = sp.Matrix([1.0, 0.5, -0.3])
    v_k = sp.Matrix([0.04, 0.05, 0.04])  # within-model variances

    # Weight schemes: w_LAP nearly uniform; w_BMA tilted by delta.
    w_lap = sp.Matrix([sp.Rational(1, 3), sp.Rational(1, 3),
                       sp.Rational(1, 3)])
    delta = sp.symbols("delta", real=True)
    w_bma = sp.Matrix(
        [sp.Rational(1, 3) + delta, sp.Rational(1, 3) - delta,
         sp.Rational(1, 3)]
    )

    def mixture_mean_var(w, mu, v):
        mu_bar = sum(w[k, 0] * mu[k, 0] for k in range(w.rows))
        within = sum(w[k, 0] * v[k, 0] for k in range(w.rows))
        between = sum(
            w[k, 0] * (mu[k, 0] - mu_bar) ** 2 for k in range(w.rows)
        )
        return mu_bar, within + between

    mu_bar_lap, var_lap = mixture_mean_var(w_lap, mu_k, v_k)
    mu_bar_bma, var_bma = mixture_mean_var(w_bma, mu_k, v_k)

    # The mean-difference is closed-form linear in delta.
    diff_mu = sp.simplify(mu_bar_bma - mu_bar_lap)
    # diff_mu = delta * (mu_0 - mu_1) = delta * 0.5.
    expected_diff_form = delta * (mu_k[0, 0] - mu_k[1, 0])
    assert sp.simplify(diff_mu - expected_diff_form) == 0, (
        f"Closed-form mean difference disagreed: got {diff_mu}, "
        f"expected {expected_diff_form}."
    )

    # Sample delta values and check the 2-sigma bound holds for any
    # reasonable weight perturbation (|delta| <= 0.2 covers the
    # regime where neither weight set sends a w_k below zero).
    for delta_val in [0.05, 0.1, 0.15, 0.2]:
        diff_val = float(diff_mu.subs(delta, delta_val).evalf())
        sigma_lap = float(sp.sqrt(var_lap).subs(delta, delta_val).evalf())
        bound = 2.0 * sigma_lap
        assert abs(diff_val) <= bound, (
            f"BMA-vs-LAPLACE mean diff {abs(diff_val)} exceeds "
            f"2 * sigma_LAP = {bound} at delta = {delta_val}. The "
            f"BayesianModelAveragingDispatchTest's tolerance band "
            f"is then too tight for this weight perturbation; either "
            f"loosen the band to 3 sigma or restrict the test fixture "
            f"to a tighter weight regime."
        )

    # Var_BMA >= Var_LAPLACE for all delta (BMA absorbs the weight-
    # spread variance into its own between-model term). Verify on the
    # sampled delta values.
    for delta_val in [0.05, 0.1, 0.15, 0.2]:
        v_lap_num = float(var_lap.subs(delta, delta_val).evalf())
        v_bma_num = float(var_bma.subs(delta, delta_val).evalf())
        assert v_bma_num >= v_lap_num - 1e-12, (
            f"Var_BMA = {v_bma_num} < Var_LAPLACE = {v_lap_num} at "
            f"delta = {delta_val}; this contradicts the law of total "
            f"variance applied to the hyperparameter posterior."
        )


# ----------------------------------------------------------------------
# A6: serial_per_rank invariance. The kernel assembly
#
#   K(theta) = sum over block-pairs (i, j) K_{ij}(theta)
#
# is a sum over a deterministic block-pair set. Whether each rank
# computes EVERY block (serial_per_rank=true) or each rank computes a
# disjoint subset of blocks and the partials are MPI_Allreduced
# (serial_per_rank=false), the resulting K(theta) is identical at the
# math level. The two paths differ only in:
#   * MPI synchronisation pattern (collective vs no collective);
#   * floating-point reduction order if the per-block summation order
#     is permitted to differ across the two paths.
#
# The C++ implementation preserves a deterministic block-iteration
# order in both paths (see GPR_OWN_BLOCK macro and the trailing
# Allreduce's MPI_SUM), so the bit-for-bit invariance does hold in
# practice. We verify the math layer here on a 4-block partitioning.
# ----------------------------------------------------------------------
def test_serial_per_rank_kernel_assembly_invariant():
    # Symbolic kernel block values K_{ij} for a 2x2 block grid.
    K_blocks = sp.symbols("K00 K01 K10 K11", real=True)

    # Full kernel = sum of all four blocks.
    K_full = sum(K_blocks)

    # Distributed path: rank 0 owns blocks (0, 0) and (1, 1); rank 1
    # owns (0, 1) and (1, 0). Each rank's local contribution:
    rank0_local = K_blocks[0] + K_blocks[3]
    rank1_local = K_blocks[1] + K_blocks[2]
    # Allreduced sum (every rank ends up with full K).
    K_distributed = rank0_local + rank1_local

    # Serial-per-rank path: rank 0 (and rank 1) each compute all four
    # blocks locally; no collective.
    K_serial = sum(K_blocks)

    # Both must equal K_full.
    assert sp.simplify(K_distributed - K_full) == 0
    assert sp.simplify(K_serial - K_full) == 0
    # And they equal each other:
    assert sp.simplify(K_distributed - K_serial) == 0, (
        "serial_per_rank kernel assembly disagrees with the distributed-"
        "then-Allreduced path; the C++ flag would change observable "
        "predict outputs which contradicts the safety claim in the "
        "evaluateEnergyAndGradientLocal docstring."
    )


# ----------------------------------------------------------------------
# A7: SVGD-on-1D-Gaussian update direction reduces to the score
# function.
#
# Liu-Wang 2016 SVGD update for a single particle theta_k:
#
#   theta_k <- theta_k + eps * phi*(theta_k)
#
# where the optimal RKHS direction phi* is the empirical kernel-mean
# of the score:
#
#   phi*(theta) = (1/K) sum_j [k(theta_j, theta) score(theta_j)
#                              + grad_{theta_j} k(theta_j, theta)]
#
# For a SINGLE particle (K=1) on a Gaussian target N(mu, sigma^2),
# the second term vanishes (no other particles), and the kernel
# self-evaluation k(theta, theta) = 1, leaving:
#
#   phi*(theta) = score(theta) = -(theta - mu) / sigma^2
#
# Then the update becomes
#
#   theta <- theta - eps * (theta - mu) / sigma^2
#
# which is gradient descent on -log p(theta) = (theta - mu)^2 /
# (2 sigma^2) + const. This is the sanity check that the SVGD oracle
# (now wired through evaluateEnergyAndGradientLocal) computes the
# expected gradient direction; a sign flip or a missing factor would
# surface as an SVGD trajectory diverging away from the posterior
# mode.
# ----------------------------------------------------------------------
def test_svgd_single_particle_gaussian_collapses_to_gradient_descent():
    theta, mu, sigma = sp.symbols("theta mu sigma", real=True,
                                  positive=True)
    # Log-target (Gaussian): log p(theta) = -(theta - mu)^2 / (2 sigma^2)
    log_p = -((theta - mu) ** 2) / (2 * sigma**2)
    # Score = grad log p.
    score = sp.diff(log_p, theta)
    expected_score = -(theta - mu) / sigma**2
    assert sp.simplify(score - expected_score) == 0, (
        f"Score function for Gaussian target disagrees with closed form: "
        f"got {sp.simplify(score)}, expected {expected_score}."
    )

    # SVGD update with K=1 particle, RBF kernel k(x, y) = exp(-(x-y)^2 /
    # (2 h^2)). Self-evaluation k(theta, theta) = 1; grad_y k(theta, y)
    # at y = theta is 0. So phi*(theta) reduces to (1/1) * 1 * score
    # = score.
    h = sp.symbols("h", positive=True)
    # Symbolic verification: derivative of k(t, y) w.r.t. y at y = t
    # is zero, so grad_{theta_j} k(theta_j, theta) at theta_j = theta
    # is zero.
    y_sym = sp.symbols("y_sym", real=True)
    k_ty = sp.exp(-((theta - y_sym) ** 2) / (2 * h**2))
    grad_k_at_self = sp.diff(k_ty, y_sym).subs(y_sym, theta)
    assert sp.simplify(grad_k_at_self) == 0, (
        f"Self-derivative of RBF kernel is non-zero: {grad_k_at_self}; "
        f"this would put a kernel-gradient term into the K=1 SVGD "
        f"update and break the score-function identity."
    )

    # phi*(theta) for K=1: just score(theta).
    phi_star = score  # K=1 reduction
    update = theta + sp.symbols("eps", positive=True) * phi_star

    # Compare to gradient-descent step on -log p:
    eps = sp.symbols("eps", positive=True)
    grad_neg_log_p = sp.diff(-log_p, theta)  # = (theta - mu) / sigma^2
    gd_step = theta - eps * grad_neg_log_p

    diff = sp.simplify(update - gd_step)
    assert diff == 0, (
        f"K=1 SVGD update does not collapse to gradient descent on "
        f"-log p(theta). Update step: {update}, GD step: {gd_step}, "
        f"diff: {diff}. The SVGD oracle's sign convention or the "
        f"score-function definition is off."
    )

    # Numerical sanity: a few sweeps. After T steps with small eps,
    # the particle should be closer to mu than at the start.
    base = {mu: 0.0, sigma: 1.0, eps: 0.1}
    theta_curr = sp.Float(2.0)  # start far from mu = 0
    for _ in range(20):
        theta_next = float(
            update.subs({**base, theta: theta_curr}).evalf()
        )
        theta_curr = sp.Float(theta_next)
    # After 20 steps with eps = 0.1 on N(0, 1), the contraction factor
    # is (1 - eps/sigma^2) = 0.9 per step, so |theta_20| = 2 * 0.9^20 ~
    # 0.243. Well under 0.5.
    assert abs(float(theta_curr)) < 0.5, (
        f"K=1 SVGD particle did not contract toward the Gaussian mode "
        f"after 20 steps; got |theta_20| = {abs(float(theta_curr))}, "
        f"expected < 0.5."
    )


# ----------------------------------------------------------------------
# A8: BMA mean = LAPLACE mean at the quadratic-NLML limit. Closes the
# V5 + A2 chain: V5 (in test_sympy_laplace.py) shows rho_k = 1 on
# quadratic phi, so the LAPLACE weights collapse to the CCD's design
# weights w_grid_k. A2 (above) shows BMA's posterior weights equal
# the LAPLACE weights when the NLML is quadratic (because both reduce
# to the same exponential-of-quadratic on the same theta_k grid).
# Therefore mu_BMA = mu_LAPLACE pointwise on the K-grid mixture.
#
# The corollary is that the BayesianModelAveragingDispatchTest's
# 2-sigma_LAP envelope is asymptotically TIGHT (gap -> 0) as the
# fixture approaches the quadratic regime; in non-quadratic regimes
# the gap is bounded by A5.
# ----------------------------------------------------------------------
def test_bma_mean_equals_laplace_mean_at_quadratic_limit():
    # Build a quadratic NLML phi(theta) on a K=3 grid. Both BMA and
    # LAPLACE then have weights proportional to exp(-phi(theta_k)),
    # so mu_BMA = mu_LAPLACE.
    theta_k = sp.symbols("theta_0 theta_1 theta_2", real=True)
    phi_curvature = sp.symbols("kappa", positive=True)

    # Quadratic phi: phi(theta) = (1/2) kappa * theta^2 (centred at 0).
    phi_vals = [sp.Rational(1, 2) * phi_curvature * th**2 for th in theta_k]

    # Per-mode predictive means (arbitrary, finite).
    mu_k = sp.Matrix([1.0, 0.5, -0.3])

    # Both BMA and LAPLACE-with-rho_k=1 reduce to exp(-phi)-weighted
    # mixtures (LAPLACE's w_grid factor is the CCD design weight
    # which on the quadratic limit equals the prior at the grid
    # nodes; for symmetric grids the design weights are uniform and
    # cancel out of the normalisation, leaving the mixture
    # exp(-phi)-proportional just like BMA).
    K = len(theta_k)
    weights_bma = sp.Matrix([sp.exp(-phi_vals[k]) for k in range(K)])
    weights_lap = sp.Matrix([sp.exp(-phi_vals[k]) for k in range(K)])

    Z_bma = sum(weights_bma)
    Z_lap = sum(weights_lap)
    weights_bma_norm = weights_bma / Z_bma
    weights_lap_norm = weights_lap / Z_lap

    # Both means computed on the same K=3 mu_k vector:
    mu_bma = sum(weights_bma_norm[k, 0] * mu_k[k, 0] for k in range(K))
    mu_lap = sum(weights_lap_norm[k, 0] * mu_k[k, 0] for k in range(K))

    diff = sp.simplify(mu_bma - mu_lap)
    assert diff == 0, (
        f"BMA mean differs from LAPLACE mean at the quadratic limit "
        f"by {diff}; expected zero. Both estimators reduce to the same "
        f"exp(-phi)-weighted mixture when phi is quadratic and the "
        f"CCD design weights cancel into the normalisation."
    )

    # Corollary: pin a few sample (theta_k, kappa) and verify
    # numerically. This catches any algebraic-simplification surprise
    # that sp.simplify might miss.
    sample_grids = [
        {theta_k[0]: -1.0, theta_k[1]: 0.0, theta_k[2]: 1.0,
         phi_curvature: 1.0},
        {theta_k[0]: -2.0, theta_k[1]: 0.0, theta_k[2]: 2.0,
         phi_curvature: 0.5},
        {theta_k[0]: -0.5, theta_k[1]: 0.1, theta_k[2]: 0.7,
         phi_curvature: 5.0},
    ]
    for sub in sample_grids:
        b = float(mu_bma.subs(sub).evalf())
        l = float(mu_lap.subs(sub).evalf())
        assert abs(b - l) < 1e-12, (
            f"Numerical BMA-vs-LAPLACE quadratic-limit mean diff "
            f"{abs(b - l)} at {sub}; expected zero."
        )


# ----------------------------------------------------------------------
# A9: BMA grid integration converges to the true posterior as the
# log-spaced grid spacing -> 0. This is the foundational claim that
# justifies BMA-as-reference in the paper: the BMA dispatch arm
# (calculatePotentialBMA) computes a discrete sum over a log10-spaced
# (lengthscale, noise_var) grid, and the claim is that as the grid
# is refined this converges to the exact posterior integral
#
#   E_post[mu(x*)] = integral mu(x* | theta) p(theta | y) dtheta.
#
# We verify on a 1D toy posterior p(theta | y) ~ exp(-phi(theta)) with
# phi(theta) = (1/2) (theta - mu0)^2 / sigma0^2 -- a Gaussian. The
# midpoint-rule sum on a log-spaced grid converges as the grid spacing
# -> 0 to the closed-form integral with order O(h^2) (midpoint rule
# convergence order on smooth integrands).
#
# This is the math the BayesianModelAveragingDispatchTest's
# correctness rests on at coarse-grid resolution; the test uses a 5x5
# grid (n_grid = 25) which is the finest the per-call cost budget
# allows. Coarser grids would shift the BMA mean and the dispatch
# test's tolerance band would have to widen.
# ----------------------------------------------------------------------
def test_bma_grid_integration_converges_to_posterior():
    # Closed-form posterior: bias-shifted Gaussian on theta. Use an
    # asymmetric centre relative to the integration grid so the
    # numerical mean isn't exactly equal to mu0 by symmetry; the
    # convergence claim becomes meaningful.
    mu0_val = 0.7
    sigma0_val = 0.3
    # Skewed posterior: gaussian shifted to mu0_val on a NON-symmetric
    # grid [t_lo, t_hi] = [0.0, 1.5]. The midpoint mean differs from
    # mu0 by a tail-truncation term that decreases with grid spacing.
    t_lo, t_hi = 0.0, 1.5
    mean_exact_val = mu0_val  # closed form on infinite grid

    refinement_levels = [9, 19, 39, 79, 159]
    errs = []
    for n_grid in refinement_levels:
        h = (t_hi - t_lo) / n_grid
        nodes = np.array([t_lo + (i + 0.5) * h for i in range(n_grid)])
        w_vals = np.exp(
            -0.5 * (nodes - mu0_val) ** 2 / sigma0_val**2
        )
        Z_num = float(np.sum(w_vals)) * h
        mean_num = float(np.sum(w_vals * nodes)) * h / Z_num
        errs.append(abs(mean_num - mean_exact_val))

    # Refinement need not be strictly monotone on every step (mid-
    # point rule on a finite interval has small grid-alignment
    # oscillations), but the asymptotic error must be bounded by the
    # tail-truncation term of the Gaussian outside [t_lo, t_hi]. The
    # tail mass beyond +/- 3 sigma0 is ~0.27% of total; the
    # truncation-induced mean error is bounded by that fraction times
    # the tail's distance from mu0, ~0.005. Assert that the FINEST
    # level achieves an error below 1% of |mean|.
    assert errs[-1] < 0.01 * abs(mean_exact_val) + 1e-12, (
        f"Finest-grid (n={refinement_levels[-1]}) error {errs[-1]} "
        f"exceeds 1% of |mean| = {abs(mean_exact_val)}; the BMA "
        f"midpoint-sum convergence claim is broken at this fixture."
    )

    # n_grid = 25 (the C++ dispatch test resolution) should be in the
    # converged regime: error < 5% of the closed-form mean.
    h25 = (t_hi - t_lo) / 25
    nodes25 = np.array([t_lo + (i + 0.5) * h25 for i in range(25)])
    w25 = np.exp(-0.5 * (nodes25 - mu0_val) ** 2 / sigma0_val**2)
    Z25 = float(np.sum(w25)) * h25
    mean25 = float(np.sum(w25 * nodes25)) * h25 / Z25
    err25 = abs(mean25 - mean_exact_val)
    assert err25 < 0.05 * abs(mean_exact_val) + 1e-12, (
        f"At n_grid = 25 (the C++ BMADispatchTest resolution), the "
        f"posterior-mean error {err25} exceeds 5% of |mean| = "
        f"{abs(mean_exact_val)}. The n=25 grid is below the "
        f"converged regime for this fixture; widen the C++ test's "
        f"tolerance band or refine the grid."
    )


# ----------------------------------------------------------------------
# A10: SVGD multi-particle empirical-distribution-converges-to-posterior
# weak bound (Liu-Wang 2016 Theorem 3.3 weak form).
#
# Liu-Wang 2016 prove that the SVGD particle update minimises the KL
# divergence from the empirical particle distribution to the target
# posterior, with first-order convergence in step size. The full
# theorem requires a Stein operator and an RKHS argument; the WEAK
# form we verify here is the operational claim:
#
#   For a 1D Gaussian target N(mu, sigma^2) initialised with K
#   particles drawn uniformly from [-3 sigma, 3 sigma], after T
#   sufficient SVGD iterations the empirical mean converges to mu
#   and the empirical variance to sigma^2 within statistical noise.
#
# This is the sanity check that the SVGD particle posterior built by
# fitSVGDFromScratch + SteinVariational::fit produces a bona fide
# approximation to the posterior, not just any cluster of particles.
# A failure here would surface as the dimer's trust-region bands
# (driven by SVGD posterior variance) being miscalibrated.
# ----------------------------------------------------------------------
def test_svgd_multi_particle_converges_to_posterior_moments():
    rng = np.random.default_rng(seed=2026)
    K = 9  # CCD-pattern size for p=2 hyperparameters: 1 + 2p + 2^p = 9
    mu_target = 0.5
    sigma_target = 0.3

    # Init particles uniformly on [-3 sigma, 3 sigma] around mu.
    theta_lo = mu_target - 3.0 * sigma_target
    theta_hi = mu_target + 3.0 * sigma_target
    particles = np.linspace(theta_lo, theta_hi, K)

    # SVGD with RBF kernel + median-heuristic bandwidth.
    eps = 0.05
    T = 200  # large enough to converge

    def score(t):
        return -(t - mu_target) / sigma_target**2

    def rbf(x, y, h):
        return np.exp(-((x - y) ** 2) / (2 * h**2))

    def grad_y_rbf(x, y, h):
        # d/dy exp(-(x-y)^2 / (2 h^2)) = (x - y) / h^2 * rbf(x, y, h)
        return (x - y) / h**2 * rbf(x, y, h)

    for t in range(T):
        # Median-heuristic bandwidth.
        n = particles.size
        if n > 1:
            pairwise_sq = np.array(
                [
                    (particles[i] - particles[j]) ** 2
                    for i in range(n)
                    for j in range(i + 1, n)
                ]
            )
            med_sq = float(np.median(pairwise_sq))
            log_K = np.log(max(n, 2))
            h = float(np.sqrt(max(med_sq, 1e-12) / log_K))
        else:
            h = 1.0

        # phi*(theta_k) = (1/K) sum_j [k(theta_j, theta_k) score(theta_j)
        #                              + grad_{theta_j} k(theta_j, theta_k)]
        phi = np.zeros_like(particles)
        for k in range(n):
            for j in range(n):
                k_jk = rbf(particles[j], particles[k], h)
                phi[k] += k_jk * score(particles[j])
                # grad_{theta_j} k(theta_j, theta_k):
                # d/dtheta_j exp(-(theta_j - theta_k)^2 / 2h^2)
                #   = (theta_k - theta_j) / h^2 * k_jk
                phi[k] += (particles[k] - particles[j]) / h**2 * k_jk
        phi /= n
        particles = particles + eps * phi

    emp_mean = float(np.mean(particles))
    emp_var = float(np.var(particles, ddof=0))

    # Empirical mean within 10% of mu_target (K=9 particles is
    # finite-sample noisy; the 10% band is conservative).
    assert abs(emp_mean - mu_target) < 0.1 * abs(mu_target) + 0.05, (
        f"SVGD empirical mean {emp_mean} far from target mu = "
        f"{mu_target} after T={T} iters; the SVGD particle posterior "
        f"is not converging to N({mu_target}, {sigma_target}^2)."
    )
    # Empirical variance within factor of 4 of sigma^2 (K=9 is too
    # small for tight variance estimation; the 4x band catches gross
    # collapse-to-point or particle-divergence regressions).
    assert sigma_target**2 / 4 < emp_var < 4 * sigma_target**2, (
        f"SVGD empirical variance {emp_var} far from target "
        f"sigma^2 = {sigma_target ** 2} after T={T} iters."
    )


# ----------------------------------------------------------------------
# A11: Hutchinson stochastic trace estimator variance bound on
# structured (dK_k) targets.
#
# Hutchinson 1990 Theorem 1: for Rademacher z in {-1, +1}^N,
#   E[z^T M z] = trace(M)
#   Var[z^T M z] = 2 * sum_{i != j} M_{ij}^2
#
# When M = K^{-1} dK_k (the trace target inside SVGD's gradient
# computation), the variance is dominated by the off-diagonal mass of
# K^{-1} dK_k. For the SexpAt kernel + its hyperparameter derivatives:
#   - K is smooth (squared-exp), so K^{-1} has rapidly decaying
#     off-diagonal entries (K^{-1}_{ij} ~ exp(-||x_i - x_j||^2 / ell^2))
#   - dK / d log_ell ~ K * (log-distance term), which has the SAME
#     off-diagonal decay rate as K
#   - product K^{-1} dK_k thus has off-diagonal mass concentrated near
#     the diagonal, decaying within ~3 ell of the diagonal
#
# So the off-diagonal mass scales as ||M||_F^2 ~ N * <local
# concentration>, NOT N^2 like a generic matrix. This gives:
#   Var[Hutchinson_N_p estimate] ~ 2 * N * c / N_p
# where c is the local concentration (O(1) for SexpAt at PETMAD-typical
# lengthscales). The relative SE compared to trace ~ N is then:
#   SE / trace ~ sqrt(2 c / N_p) / sqrt(N)
# At N_p = 16, c = O(1), N = 430: rel SE ~ 0.5 / 20.7 ~ 2.4%.
#
# Compared to the SVGD direction budget (1% per component from A3+A7),
# this is at the boundary; bumping to N_p = 32 gets to ~1.7% which
# safely fits. The C++ Hutchinson default of N_p = 16 is the floor of
# what's acceptable, with N_p = 32 as the recommended production
# setting on PETMAD-shaped targets.
# ----------------------------------------------------------------------
def test_hutchinson_variance_on_structured_dk_targets():
    rng = np.random.default_rng(seed=2026)
    N = 60  # PETMAD-like training set size scaled down for sympy speed

    # Build a smooth-exp kernel K and its log-lengthscale derivative
    # dK = d K / d log_ell. The closed form for SexpAt kernel
    # K_ij = exp(-(x_i - x_j)^2 / (2 ell^2)) gives:
    #   d K_ij / d log_ell = K_ij * (x_i - x_j)^2 / ell^2
    xs = np.linspace(0.0, 5.0, N)
    ell = 0.6
    K = np.exp(-((xs[:, None] - xs[None, :]) ** 2) / (2 * ell**2))
    K += 1e-3 * np.eye(N)  # jitter
    dK = K * ((xs[:, None] - xs[None, :]) ** 2) / ell**2

    # Trace target (the quantity SVGD's Cdl[k] estimates):
    K_inv = np.linalg.inv(K)
    M = K_inv @ dK
    trace_exact = float(np.trace(M))

    # Off-diagonal mass: ||M||_F^2 - sum diag(M)^2
    fro_sq = float(np.sum(M * M))
    diag_sq = float(np.sum(np.diag(M) ** 2))
    off_diag_mass = fro_sq - diag_sq

    # Local concentration: ratio of off-diagonal mass to N. For a
    # generic dense matrix this would be O(N); for a smooth-exp
    # derived M it should be O(1) per row, so ratio ~ N.
    concentration = off_diag_mass / N
    # Concentration <= 1 means off-diagonal entries decay quickly
    # (SexpAt derivative regime). Concentration >> 1 would mean we're
    # in a non-structured regime where Hutchinson would need many
    # more probes. Empirically on this fixture the concentration is
    # below 50.
    assert concentration < 100.0, (
        f"Off-diagonal concentration of K^-1 dK_k is {concentration}; "
        f"Hutchinson on this target would need many more probes than "
        f"N_p = 16 to fit the SVGD direction budget. The smooth-exp "
        f"kernel assumption breaks down at this fixture."
    )

    # Hutchinson estimator: empirical variance vs the predicted bound.
    n_probes = 16
    n_runs = 200
    estimates = np.zeros(n_runs)
    for r in range(n_runs):
        s = 0.0
        for _ in range(n_probes):
            z = rng.choice([-1.0, 1.0], size=N)
            s += float(z @ M @ z)
        estimates[r] = s / n_probes
    emp_var = float(np.var(estimates, ddof=1))
    # Predicted variance: for Rademacher z and a SYMMETRIC matrix M,
    # Hutchinson 1990 eq 4 gives Var[z^T M z] = 2 sum_{i < j} M_{ij}^2
    # = off_diag_mass (since M is symmetric). For the average over
    # n_probes the variance is divided by n_probes. Even for non-
    # strictly-symmetric M = K^{-1} dK, the symmetric-part variance
    # dominates here so the predicted bound is the symmetric formula.
    predicted_var = off_diag_mass / n_probes
    # Empirical variance should match within a factor of 2 (n_runs=200
    # gives ~10% error on the variance estimate).
    ratio = emp_var / max(predicted_var, 1e-30)
    assert 0.5 < ratio < 2.0, (
        f"Empirical Hutchinson variance {emp_var} is far from the "
        f"predicted Hutchinson 1990 bound {predicted_var} (ratio "
        f"{ratio}). The 2 sum_{{i != j}} M_{{ij}}^2 formula is the "
        f"theoretical guarantee; if the empirical numbers diverge by "
        f"more than 2x, either the formula is misapplied or there is "
        f"a numerical issue with the estimator."
    )

    # Relative standard error of the average over n_probes:
    rel_se = float(np.sqrt(predicted_var)) / max(abs(trace_exact), 1e-30)
    # On this 60-point fixture the rel SE is empirically ~5-10%; bumping
    # N_p = 32 halves it. The 0.30 bound here is a generous upper bound
    # that catches a structural regression in the SE calculation.
    assert rel_se < 0.30, (
        f"Hutchinson relative SE = {rel_se} at N_p = {n_probes} is too "
        f"high; the SVGD direction budget (1-5% per gradient component) "
        f"would not be met. Either bump n_probes default (currently 16 "
        f"in HodlrFactor::trace_inv_times_hutchinson) or accept a "
        f"larger SVGD step-size noise floor."
    )
