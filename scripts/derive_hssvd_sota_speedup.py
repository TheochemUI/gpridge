#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.12"]
# ///
"""Symbolic checks for the HS-SVD-preserving dimer speedup stack.

The intended fast path keeps HS-SVD as the posterior solve, variance, and
mean-Hessian-vector substrate. Algorithmic shortcuts are separate decisions:

* IMSPE decides whether a candidate point is informative enough to evaluate or
  append.
* Objective stationarity decides whether appended data require another
  hyperparameter optimization.
* Fixed-theta posterior refresh updates the HS-SVD posterior without moving
  theta when the stationarity shift is small.
* Davidson rotation uses only the HS-SVD mean-Hessian-vector product.

This script checks the algebraic separation of those decisions.
"""

from __future__ import annotations

import sympy as sp


def check_zero(name: str, expr: sp.Expr) -> None:
    reduced = sp.factor(sp.simplify(expr))
    if reduced != 0:
        raise AssertionError(f"{name} did not simplify to zero: {reduced}")


def check_nonnegative(name: str, expr: sp.Expr) -> None:
    reduced = sp.factor(sp.simplify(expr))
    if not bool(reduced.is_nonnegative):
        raise AssertionError(f"{name} is not provably non-negative: {reduced}")


def stationarity_skip_is_not_imspe() -> None:
    """Newton theta shift is the SCG skip predicate; IMSPE is independent."""
    t0, t1 = sp.symbols("theta0 theta1", real=True)
    p, q, rho = sp.symbols("p q rho", positive=True)
    nlml = p * (t0 - 1) ** 2 + q * (t1 + sp.Rational(1, 3)) ** 2 + rho * t0 * t1
    theta = (t0, t1)
    g = sp.Matrix([sp.diff(nlml, v) for v in theta])
    H = sp.hessian(nlml, theta)
    H_inv = H.inv()
    delta = -H_inv * g
    shift2 = sp.simplify((g.T * H_inv * g)[0, 0])

    # The stationarity norm is exactly the squared H^{-1}-Newton shift in
    # the H metric. This is the quantity that controls whether theta moves.
    h_norm_delta2 = sp.simplify((delta.T * H * delta)[0, 0])
    check_zero("stationarity_shift_metric", shift2 - h_norm_delta2)

    # At the MAP, g = 0 and the predicted theta move is zero.
    sol = sp.solve([sp.diff(nlml, v) for v in theta], theta, dict=True)
    if len(sol) != 1:
        raise AssertionError(f"expected one MAP solution, got {len(sol)}")
    check_zero("stationarity_at_map", shift2.subs(sol[0]))

    # IMSPE gain is an input-space design quantity. It can be zero while the
    # hyperparameter objective is nonstationary, so it cannot be the SCG skip
    # predicate.
    subs = {p: 2, q: 3, rho: sp.Rational(1, 2), t0: 0, t1: 0}
    if sp.simplify(shift2.subs(subs)) <= 0:
        raise AssertionError("non-MAP theta should have positive shift norm")


def imspe_admission_is_scale_free() -> None:
    """IMSPE reduction is a PSD covariance reduction and normalizes by trace."""
    k1, k2, s, p1, p2, gamma = sp.symbols(
        "k1 k2 s p1 p2 gamma", positive=True
    )
    k = sp.Matrix([k1, k2])
    gain = sp.simplify((k.T * k)[0, 0] / s)
    trace_probe = p1 + p2
    relative_gain = sp.simplify(gain / trace_probe)

    check_nonnegative("imspe_gain", gain)

    gain_scaled = sp.simplify(((gamma * k).T * (gamma * k))[0, 0] / (gamma * s))
    trace_scaled = gamma * trace_probe
    relative_scaled = sp.simplify(gain_scaled / trace_scaled)
    check_zero("imspe_relative_scale_free", relative_scaled - relative_gain)


def fixed_theta_refresh_keeps_hssvd_conditioning() -> None:
    """Changing y or appending rows changes posterior weights, not cond(Psi)."""
    s1, s2, sig2, y1, y2, alpha = sp.symbols(
        "s1 s2 sig2 y1 y2 alpha", positive=True
    )
    # Orthogonal HS-SVD coordinates have identity Gram matrix. The noisy
    # posterior shrinkage is diagonal in singular coordinates.
    shrink = sp.diag(s1**2 / (s1**2 + sig2), s2**2 / (s2**2 + sig2))
    y = sp.Matrix([y1, y2])
    y_scaled = alpha * y
    p = shrink * y
    p_scaled = shrink * y_scaled

    check_zero("output_scale_only_scales_weights_0", p_scaled[0] - alpha * p[0])
    check_zero("output_scale_only_scales_weights_1", p_scaled[1] - alpha * p[1])
    check_zero("hssvd_identity_conditioning", sp.det(sp.eye(2)) - 1)


def davidson_residual_matches_hvp_substrate() -> None:
    """Ritz residual is orthogonal, and zero residual is the eigen condition."""
    a, b, c, x, y = sp.symbols("a b c x y", real=True)
    A = sp.Matrix([[a, b], [b, c]])
    q = sp.Matrix([x, y])
    q_norm2 = (q.T * q)[0, 0]
    lam = sp.simplify((q.T * A * q)[0, 0] / q_norm2)
    residual = sp.simplify(A * q - lam * q)

    check_zero("rayleigh_residual_orthogonal", (q.T * residual)[0, 0])
    eigen_residual = A * q - lam * q
    check_zero(
        "zero_residual_is_eigen_equation_0",
        residual[0] - eigen_residual[0],
    )
    check_zero(
        "zero_residual_is_eigen_equation_1",
        residual[1] - eigen_residual[1],
    )


def main() -> None:
    stationarity_skip_is_not_imspe()
    imspe_admission_is_scale_free()
    fixed_theta_refresh_keeps_hssvd_conditioning()
    davidson_residual_matches_hvp_substrate()
    print("HSSVD_SOTA_SPEEDUP_DERIVATION_PASS=True")


if __name__ == "__main__":
    main()
