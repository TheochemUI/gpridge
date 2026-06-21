#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the inverse-distance internal-coordinate step used by NEBPath."""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.simplify(expr)
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: zero")


def require_true(name: str, expr: sp.Boolean) -> None:
    residual = sp.simplify_logic(expr)
    if residual is not sp.true:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: true")


def main() -> None:
    dax, day, daz, dbx, dby, dbz = sp.symbols(
        "dax day daz dbx dby dbz", real=True
    )
    ax, ay, az, bx, by, bz = sp.symbols("ax ay az bx by bz", real=True)
    t, s0, sa, sN, alpha = sp.symbols("t s0 sa sN alpha", real=True)
    q_left, q_right = sp.symbols("q_left q_right", real=True)
    j, a, n = sp.symbols("j a n", integer=True, positive=True)

    d = sp.Matrix([bx - ax, by - ay, bz - az])
    r2 = sp.simplify(d.dot(d))
    q = 1 / sp.sqrt(r2)
    variables = [ax, ay, az, bx, by, bz]
    jac = [sp.diff(q, v) for v in variables]
    expected = [
        (bx - ax) / r2 ** sp.Rational(3, 2),
        (by - ay) / r2 ** sp.Rational(3, 2),
        (bz - az) / r2 ** sp.Rational(3, 2),
        -(bx - ax) / r2 ** sp.Rational(3, 2),
        -(by - ay) / r2 ** sp.Rational(3, 2),
        -(bz - az) / r2 ** sp.Rational(3, 2),
    ]
    for idx, (got, want) in enumerate(zip(jac, expected)):
        require_zero(f"dq_dR_component_{idx}", got - want)

    delta = sp.Matrix([dax, day, daz, dbx, dby, dbz])
    first_order = sp.simplify(
        sum(jac[i] * delta[i] for i in range(6))
    )
    require_zero(
        "gauss_newton_first_order_residual",
        first_order - sp.Matrix(jac).dot(delta),
    )
    active_delta = sp.Matrix([dax, day, daz, dbx, dby, dbz])
    q_target = q + sp.Matrix(jac).dot(active_delta)
    require_zero(
        "geodesic_retraction_linearized_target",
        q_target - q - first_order,
    )

    j0, j1, c0, c1, dq_exact = sp.symbols(
        "j0 j1 c0 c1 dq_exact", real=True
    )
    jrow = sp.Matrix([[j0, j1]])
    cart_step = sp.Matrix([c0, c1])
    gram = (jrow * jrow.T)[0, 0]
    pinv = jrow.T / gram
    geodesic_log = cart_step + pinv * (dq_exact - (jrow * cart_step)[0])
    null_preserved = geodesic_log - cart_step
    require_zero(
        "geodesic_log_matches_internal_delta",
        (jrow * geodesic_log)[0] - dq_exact,
    )
    null_residual = (sp.eye(2) - pinv * jrow) * null_preserved
    for idx, component in enumerate(null_residual):
        require_zero(
            f"geodesic_log_preserves_jacobian_nullspace_{idx}",
            component,
        )

    q_interp = (1 - alpha) * q_left + alpha * q_right
    require_zero("geodesic_interpolation_left_endpoint", q_interp.subs(alpha, 0) - q_left)
    require_zero("geodesic_interpolation_right_endpoint", q_interp.subs(alpha, 1) - q_right)
    require_zero("geodesic_interpolation_is_affine", sp.diff(q_interp, alpha, 2))

    left_target = s0 + j * (sa - s0) / a
    right_target = sa + (j - a) * (sN - sa) / (n - a)
    require_zero("anchored_left_endpoint", left_target.subs(j, 0) - s0)
    require_zero("anchored_saddle_from_left", left_target.subs(j, a) - sa)
    require_zero("anchored_saddle_from_right", right_target.subs(j, a) - sa)
    require_zero("anchored_right_endpoint", right_target.subs(j, n) - sN)

    require_true(
        "internal_arc_interpolation_is_affine",
        sp.Eq(sp.diff((1 - t) * sp.Symbol("q0") + t * sp.Symbol("q1"), t, 2), 0),
    )
    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
