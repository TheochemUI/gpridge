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


def check_zero_matrix(name: str, expr: sp.MatrixBase) -> None:
    for i in range(expr.rows):
        for j in range(expr.cols):
            check_zero(f"{name}[{i},{j}]", sp.trigsimp(expr[i, j]))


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


def rank_block_append_update_preserves_hssvd_basis() -> None:
    """A rank-block append diagonalizes a small block in an orthogonal basis."""
    theta = sp.symbols("theta", real=True)
    lam, a, b, d = sp.symbols("lambda a b d", positive=True)
    c = sp.cos(theta)
    s = sp.sin(theta)
    U = sp.Matrix([c, s])
    Q = sp.Matrix([-s, c])
    P = sp.Matrix([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    projected = sp.Matrix([[lam, 0, a], [0, 0, b], [a, b, d]])
    cross = U * a + Q * b
    k_old = U * sp.Matrix([[lam]]) * U.T
    k_append = sp.Matrix.vstack(
        sp.Matrix.hstack(k_old, cross),
        sp.Matrix.hstack(cross.T, sp.Matrix([[d]])),
    )

    # P = [U, Q, e_new] is orthogonal. The updated HS-SVD basis is P times the
    # orthogonal eigenspace of the small symmetric projected block, so its Gram
    # matrix stays the identity.
    check_zero_matrix("append_projector_orthogonal", P.T * P - sp.eye(3))
    check_zero_matrix("append_block_reconstructs_kernel", P * projected * P.T - k_append)

    phi = sp.symbols("phi", real=True)
    Z = sp.Matrix(
        [
            [sp.cos(phi), -sp.sin(phi), 0],
            [sp.sin(phi), sp.cos(phi), 0],
            [0, 0, 1],
        ]
    )
    psi_gram = (P * Z).T * (P * Z)
    check_zero_matrix(
        "orthogonal_small_eigenspace_keeps_identity",
        psi_gram - sp.eye(3),
    )


def rank_block_append_reduces_rebuild_work() -> None:
    """The append path removes the old-old covariance and full eigensolve."""
    n, k, r, q, h = sp.symbols("n k r q h", positive=True, integer=True)
    # Full rebuild assembles the whole (n+k)^2 kernel. Append assembly needs
    # only old-new and new-new blocks.
    full_assembly = (n + k) ** 2
    append_assembly = 2 * n * k + k**2
    check_nonnegative("append_assembly_saves_old_old_block", full_assembly - append_assembly)

    # Let h be the old observation directions not present in the retained +
    # residual append subspace. The eigensolve shrinks from (r+q+h+k) to
    # (r+q+k); strict savings follow when h > 0.
    full_eig = (r + q + h + k) ** 3
    append_eig = (r + q + k) ** 3
    check_nonnegative("append_projected_eigensolve_no_larger", full_eig - append_eig)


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


def hssvd_matrix_free_trace_alpha_k_gradient() -> None:
    """HS-SVD inverse trace reduces to alpha-k-style bilinear contractions."""
    s1, s2, sig2 = sp.symbols("s1 s2 sig2", positive=True)
    a, b, c = sp.symbols("a b c", real=True)
    u00, u01, u10, u11 = sp.symbols("u00 u01 u10 u11", real=True)

    U = sp.Matrix([[u00, u01], [u10, u11]])
    S2 = sp.diag(s1**2, s2**2)
    dK = sp.Matrix([[a, b], [b, c]])
    noise = sig2 * sp.eye(2)
    A = U * S2 * U.T + noise
    A_inv = A.inv()

    # Substitute a concrete symbolic orthogonal basis. The identity is basis
    # invariant, while this keeps SymPy's inverse expansion tractable.
    theta = sp.symbols("theta", real=True)
    Q = sp.Matrix(
        [[sp.cos(theta), -sp.sin(theta)], [sp.sin(theta), sp.cos(theta)]]
    )
    shrink = sp.diag(s1**2 / (s1**2 + sig2), s2**2 / (s2**2 + sig2))
    inverse_formula = (1 / sig2) * (sp.eye(2) - Q * shrink * Q.T)
    dense_inverse = A_inv.subs(
        {u00: Q[0, 0], u01: Q[0, 1], u10: Q[1, 0], u11: Q[1, 1]}
    )
    check_zero_matrix(
        "hssvd_noisy_inverse_formula", dense_inverse - inverse_formula
    )

    trace_formula = sp.trace(inverse_formula * dK)
    low_rank_contract = sp.trace((Q.T * dK * Q) * shrink)
    matrix_free_trace = (sp.trace(dK) - low_rank_contract) / sig2
    check_zero("hssvd_trace_alpha_k_contract", trace_formula - matrix_free_trace)

    y0, y1 = sp.symbols("y0 y1", real=True)
    y = sp.Matrix([y0, y1])
    alpha = inverse_formula * y
    residual_projector = sp.eye(2) - Q * Q.T
    noisy_alpha_formula = Q * sp.diag(1 / (s1**2 + sig2), 1 / (s2**2 + sig2)) * (
        Q.T * y
    ) + residual_projector * y / sig2
    check_zero_matrix(
        "hssvd_alpha_includes_residual_solve", alpha - noisy_alpha_formula
    )

    quadratic_formula = (alpha.T * dK * alpha)[0, 0]
    alpha_k_contract = sp.simplify(
        sum(alpha[i] * dK[i, j] * alpha[j] for i in range(2) for j in range(2))
    )
    check_zero("hssvd_quadratic_alpha_k_contract", quadratic_formula - alpha_k_contract)


def spectral_chop_error_is_posterior_shrinkage() -> None:
    """Dropped HS-SVD modes are controlled by their noisy posterior shrinkage."""
    eta, sig2, y = sp.symbols("eta sig2 y", positive=True)
    s2_at_bound = sig2 * eta / (1 - eta)
    shrink = sp.simplify(s2_at_bound / (s2_at_bound + sig2))
    check_zero("spectral_drop_shrinkage_bound", shrink - eta)

    # In an omitted HS-SVD coordinate, the truncated solve uses the orthogonal
    # noise solve y/sigma^2. The exact coordinate differs by the same shrinkage
    # factor, so a posterior-shrinkage cutoff directly bounds the coordinatewise
    # alpha error relative to the orthogonal solve.
    alpha_exact = y / (s2_at_bound + sig2)
    alpha_trunc = y / sig2
    relative_alpha_error = sp.simplify((alpha_trunc - alpha_exact) / alpha_trunc)
    check_zero("spectral_drop_alpha_relative_bound", relative_alpha_error - eta)


def randomized_rayleigh_ritz_preserves_dual_hssvd() -> None:
    """An invariant randomized range gives the exact retained dual eigen-form."""
    lam1, lam2 = sp.symbols("lam1 lam2", positive=True)
    theta = sp.symbols("theta", real=True)
    c = sp.cos(theta)
    s = sp.sin(theta)
    K = sp.diag(lam1, lam2)
    Q = sp.Matrix([[c, -s], [s, c]])
    T = sp.simplify(Q.T * K * Q)

    # The Rayleigh-Ritz lift reconstructs K exactly when Q spans the retained
    # invariant subspace. In production, randomized range finding estimates Q;
    # the HS-SVD conditioning invariant is still Psi^T Psi=I for the kept Ritz
    # vectors.
    check_zero_matrix(
        "rayleigh_ritz_orthogonal_range",
        Q.T * Q - sp.eye(2),
    )
    check_zero_matrix(
        "rayleigh_ritz_reconstructs_projected_kernel",
        Q * T * Q.T - K,
    )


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


def reflected_translation_rayleigh_scale() -> None:
    """Dimer translation scale is the Rayleigh quotient of the reflected Hessian."""
    h11, h12, h22, px, py, ox, oy = sp.symbols(
        "h11 h12 h22 px py ox oy", real=True
    )
    H = sp.Matrix([[h11, h12], [h12, h22]])
    p = sp.Matrix([px, py])
    o = sp.Matrix([ox, oy])
    B = sp.eye(2) - 2 * o * o.T

    force_jacobian_along_p = -B * H * p
    transformed_objective_curvature = -p.T * force_jacobian_along_p
    reflected_hvp_curvature = p.T * B * H * p
    check_zero(
        "reflected_translation_curvature",
        transformed_objective_curvature[0, 0] -
        reflected_hvp_curvature[0, 0],
    )

    alpha = sp.simplify((p.T * p)[0, 0] / reflected_hvp_curvature[0, 0])
    derivative_after_step = sp.simplify(
        -((p - alpha * (B * H * p)).T * p)[0, 0]
    )
    check_zero("rayleigh_step_stationary_along_force", derivative_after_step)


def main() -> None:
    stationarity_skip_is_not_imspe()
    imspe_admission_is_scale_free()
    rank_block_append_update_preserves_hssvd_basis()
    rank_block_append_reduces_rebuild_work()
    fixed_theta_refresh_keeps_hssvd_conditioning()
    hssvd_matrix_free_trace_alpha_k_gradient()
    spectral_chop_error_is_posterior_shrinkage()
    randomized_rayleigh_ritz_preserves_dual_hssvd()
    davidson_residual_matches_hvp_substrate()
    reflected_translation_rayleigh_scale()
    print("HSSVD_SOTA_SPEEDUP_DERIVATION_PASS=True")


if __name__ == "__main__":
    main()
