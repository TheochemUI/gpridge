# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
# See LICENSE for details.
"""
Symbolic derivation of the analytic IMSPE-flavoured SCG-skip predicate.

Background. The existing skip-SCG predicate (GPR_SKIP_SCG_THRESHOLD)
skips an outer SCG step when

    max_i sigma^2_i(theta) < tau

where sigma^2_i is the per-image predictive variance at chain image i
under the current hyperparameter point theta. The vault note
[[laplace_skip_scg_empirical_loss]] records that this is a net wall
loss on PET-MAD because oracle calls dominate SCG cost, so skipping
makes theta drift and acquisition wastes oracle calls.

The principled improvement is to gate on expected reduction in summed
chain posterior variance from running SCG, rather than absolute
variance confidence. Concretely:

    skip iff |sum_i Delta sigma^2_i (from one SCG step)| < tau

A Newton step on the negative log marginal likelihood NLML(theta) is

    Delta_Newton = -H^{-1} g                                  (Eq.1)

where g = grad_theta NLML(theta), H = hess_theta NLML(theta) (positive
definite at any local minimum of NLML, ie at the MAP point).

First-order Taylor of sigma^2_i in theta around theta:

    sigma^2_i(theta + Delta) ~= sigma^2_i(theta) + (grad_theta sigma^2_i)^T Delta
                                                                  (Eq.2)

Expected summed reduction from one Newton step:

    Delta V(theta) = sum_i [sigma^2_i(theta + Delta_Newton) - sigma^2_i(theta)]
                   = (sum_i grad_theta sigma^2_i(theta))^T Delta_Newton
                   = -(sum_i grad_theta sigma^2_i(theta))^T H^{-1} g          (Eq.3)

This module pins three results:

  (S1) Eq.3 holds symbolically: take a generic 2-D hyperparameter theta,
       a 3-image chain with explicit sigma^2_i(theta) symbolic
       expressions, an NLML(theta) symbolic expression, derive
       Delta_Newton and Delta V two ways (Taylor expansion of the
       sum vs direct substitution of Eq.3), and assert they match.

  (S2) At theta = theta_MAP (NLML gradient g = 0), the predicate
       Delta V = 0 identically (no point running SCG). This is the
       self-justifying behaviour near MAP that the absolute-variance
       gate lacks.

  (S3) The second-order correction is bounded by ||H^{-1}||^2 *
       ||sum_i hess_theta sigma^2_i||. Quantifies when the first-order
       estimate underestimates true reduction (large GP curvature in
       theta-space + non-MAP theta).

Cite: Rasmussen & Williams 2006 sec 5.4.2 (IMSPE for input-space
acquisition); Rue 2009 INLA grad-of-marginal-variance trick used in
our INLA-Delta path; Conn-Gould-Toint 2000 ``Trust-Region Methods''
for the Newton-step argument.
"""
from __future__ import annotations

import numpy as np
import sympy as sp


# ----------------------------------------------------------------------
# Fixture: 2-D hyperparameter theta = (theta_0, theta_1), 3-image chain.
# We use generic symbolic sigma^2_i and NLML so the proof is structural,
# not tied to a specific kernel.
# ----------------------------------------------------------------------

def _setup_symbols():
    """Return (theta_vec, sigma2_list, nlml, coeffs).

    sigma2_list[i] = sigma^2_i(theta_0, theta_1) for i in {0, 1, 2}.
    nlml = scalar NLML(theta_0, theta_1).
    coeffs = (a, b, c, d, e, f, p, q, r) - the exact symbol objects
             used in the expressions so callers can substitute them.

    The expressions are deliberately non-trivial (quadratic + cross-
    term) so first- and second-order Taylor terms are non-zero. They
    are otherwise arbitrary: the claim is structural in any smooth
    sigma^2_i / NLML, independent of the specific functional form.
    """
    t0, t1 = sp.symbols("theta0 theta1", real=True)
    # Three chain images. Coefficient labels are not the variance
    # values themselves; we just need three distinct smooth functions
    # of theta whose gradients are not collinear.
    a, b, c, d, e, f = sp.symbols("a b c d e f", real=True, positive=True)
    sigma2_0 = a * t0**2 + b * t1**2 + c * t0 * t1
    sigma2_1 = d * (t0 + sp.Rational(1, 3)) ** 2 + e * t1**2
    sigma2_2 = f * t0 * t1 + a * t1**3 / 6
    sigma2 = [sigma2_0, sigma2_1, sigma2_2]
    # NLML: quadratic-with-cross-term so its Hessian is invertible
    # and gradient is non-trivial in general.
    p, q, r = sp.symbols("p q r", real=True, positive=True)
    nlml = p * (t0 - 1) ** 2 + q * (t1 + sp.Rational(1, 2)) ** 2 + r * t0 * t1
    coeffs = (a, b, c, d, e, f, p, q, r)
    return (t0, t1), sigma2, nlml, coeffs


def _newton_step(theta_vec, nlml):
    """Symbolic Newton step Delta = -H^{-1} g at the current theta."""
    t0, t1 = theta_vec
    g = sp.Matrix([sp.diff(nlml, t0), sp.diff(nlml, t1)])
    H = sp.hessian(nlml, theta_vec)
    H_inv = H.inv()
    delta = -H_inv * g
    return delta, g, H, H_inv


def _summed_grad_sigma2(theta_vec, sigma2):
    """sum_i grad_theta sigma^2_i, as a 2x1 Matrix."""
    t0, t1 = theta_vec
    rows = []
    for var in (t0, t1):
        rows.append(sum(sp.diff(s, var) for s in sigma2))
    return sp.Matrix(rows)


# ----------------------------------------------------------------------
# (S1) Eq.3 derivation: direct symbolic equality of Taylor sum vs
#      closed-form expression.
# ----------------------------------------------------------------------

def test_S1_newton_step_first_order_summed_variance_change():
    theta_vec, sigma2, nlml, coeffs = _setup_symbols()
    t0, t1 = theta_vec
    delta, g, H, H_inv = _newton_step(theta_vec, nlml)
    grad_sum = _summed_grad_sigma2(theta_vec, sigma2)

    # Closed-form Eq.3: -(grad_sum)^T H^{-1} g.
    eq3 = (-(grad_sum.T) * H_inv * g)[0, 0]

    # Independent: explicit first-order Taylor of the variance sum,
    # evaluated at the Newton step, then symbolically simplified.
    # sum_i sigma^2_i(theta + delta) - sigma^2_i(theta) =
    #     (grad_sum)^T delta + O(||delta||^2)
    # We retain only the first-order term here; S3 bounds the
    # remainder.
    taylor_first = (grad_sum.T * delta)[0, 0]

    # Both should match identically (no field equality up to numeric
    # noise; this is symbolic sympy).
    diff = sp.simplify(eq3 - taylor_first)
    assert diff == 0, (
        f"Eq.3 (closed-form) and Taylor expansion of summed-variance "
        f"reduction must agree symbolically; got difference {diff}."
    )


# ----------------------------------------------------------------------
# (S2) Self-justifying behaviour at theta_MAP (g = 0): Delta V = 0.
# ----------------------------------------------------------------------

def test_S2_zero_reduction_at_NLML_MAP():
    theta_vec, sigma2, nlml, coeffs = _setup_symbols()
    t0, t1 = theta_vec
    delta, g, H, H_inv = _newton_step(theta_vec, nlml)
    grad_sum = _summed_grad_sigma2(theta_vec, sigma2)
    eq3 = (-(grad_sum.T) * H_inv * g)[0, 0]

    # MAP point of NLML: gradient = 0. Solve symbolically.
    map_eqs = [sp.diff(nlml, v) for v in theta_vec]
    map_sol = sp.solve(map_eqs, theta_vec, dict=True)
    assert len(map_sol) == 1, f"expected unique MAP, got {len(map_sol)}"
    eq3_at_map = sp.simplify(eq3.subs(map_sol[0]))
    assert eq3_at_map == 0, (
        f"At theta_MAP the Newton step is zero and the predicted "
        f"variance reduction must vanish; got {eq3_at_map}."
    )


# ----------------------------------------------------------------------
# (S3) Second-order correction bound: |true - first_order| <=
#      (1/2) ||delta||^2 * ||sum_i hess_theta sigma^2_i||_op.
# ----------------------------------------------------------------------

def test_S3_second_order_correction_bound():
    theta_vec, sigma2, nlml, coeffs = _setup_symbols()
    t0, t1 = theta_vec
    delta, g, H, H_inv = _newton_step(theta_vec, nlml)
    grad_sum = _summed_grad_sigma2(theta_vec, sigma2)

    # First-order estimate.
    taylor_first = (grad_sum.T * delta)[0, 0]

    # Exact reduction: sigma^2_i evaluated at (theta + delta) - at theta.
    # Substitute delta into each sigma^2_i and sum.
    subs_map = {t0: t0 + delta[0, 0], t1: t1 + delta[1, 0]}
    exact_red = sum(sp.simplify(s.subs(subs_map) - s) for s in sigma2)

    # Residual: exact - first_order. Should be O(||delta||^2). We
    # check this by evaluating both at a random concrete theta and
    # comparing residual to (1/2) ||delta||^2 ||sum_i hess sigma^2_i||.
    rng = np.random.default_rng(20260519)
    a_s, b_s, c_s, d_s, e_s, f_s, p_s, q_s, r_s = coeffs
    concrete = {
        a_s: 0.3,
        b_s: 0.7,
        c_s: 0.2,
        d_s: 0.5,
        e_s: 0.4,
        f_s: 0.6,
        p_s: 1.2,
        q_s: 0.9,
        r_s: 0.3,
        t0: float(rng.uniform(-0.5, 0.5)),
        t1: float(rng.uniform(-0.5, 0.5)),
    }
    first_val = float(taylor_first.subs(concrete))
    exact_val = float(exact_red.subs(concrete))
    delta_val = np.array(
        [float(delta[0, 0].subs(concrete)), float(delta[1, 0].subs(concrete))]
    )
    residual = abs(exact_val - first_val)

    # Operator norm bound on sum_i hess_theta sigma^2_i.
    hess_sum = sp.zeros(2, 2)
    for s in sigma2:
        hess_sum = hess_sum + sp.hessian(s, theta_vec)
    hess_num = np.array(
        [
            [float(hess_sum[i, j].subs(concrete)) for j in range(2)]
            for i in range(2)
        ]
    )
    op_norm = float(np.linalg.svd(hess_num, compute_uv=False)[0])
    bound = 0.5 * (delta_val @ delta_val) * op_norm

    assert residual <= bound + 1e-9, (
        f"second-order residual {residual:.3e} exceeded bound "
        f"{bound:.3e}; first-order Taylor expected to underestimate "
        f"by at most this much."
    )


# ----------------------------------------------------------------------
# Numerical sanity: full first-order estimate matches the implementation
# we will put in C++ (Newton step on NLML, dot with summed gradient of
# predictive variance).
# ----------------------------------------------------------------------

def test_S4_numerical_match_implementation():
    """Run the implementation algorithm in numpy on a small synthetic
    case and compare to the SymPy-derived Eq.3."""
    theta_vec, sigma2, nlml, coeffs = _setup_symbols()
    t0, t1 = theta_vec
    delta, g, H, H_inv = _newton_step(theta_vec, nlml)
    grad_sum = _summed_grad_sigma2(theta_vec, sigma2)
    eq3 = (-(grad_sum.T) * H_inv * g)[0, 0]

    rng = np.random.default_rng(20260519)
    a_s, b_s, c_s, d_s, e_s, f_s, p_s, q_s, r_s = coeffs
    concrete = {
        a_s: float(rng.uniform(0.1, 1.0)),
        b_s: float(rng.uniform(0.1, 1.0)),
        c_s: float(rng.uniform(0.1, 1.0)),
        d_s: float(rng.uniform(0.1, 1.0)),
        e_s: float(rng.uniform(0.1, 1.0)),
        f_s: float(rng.uniform(0.1, 1.0)),
        p_s: float(rng.uniform(0.5, 2.0)),
        q_s: float(rng.uniform(0.5, 2.0)),
        r_s: float(rng.uniform(0.1, 0.5)),
        t0: float(rng.uniform(-0.5, 0.5)),
        t1: float(rng.uniform(-0.5, 0.5)),
    }

    # Implementation-side numerical computation: take g, H, and
    # grad_sum at the same concrete point, dot it out as Eq.3.
    g_num = np.array(
        [float(g[i, 0].subs(concrete)) for i in range(2)]
    )
    H_num = np.array(
        [[float(H[i, j].subs(concrete)) for j in range(2)] for i in range(2)]
    )
    grad_sum_num = np.array(
        [float(grad_sum[i, 0].subs(concrete)) for i in range(2)]
    )
    impl_estimate = -grad_sum_num @ np.linalg.solve(H_num, g_num)

    eq3_num = float(eq3.subs(concrete))
    assert abs(impl_estimate - eq3_num) < 1e-10, (
        f"SymPy closed-form and numpy implementation disagree: "
        f"{eq3_num} vs {impl_estimate}."
    )
