#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the pullback-metric arc interpolation used by NEB reparameterization."""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def main() -> None:
    a, x0, x1, y0, y1, b00, b01, b10, b11 = sp.symbols(
        "a x0 x1 y0 y1 b00 b01 b10 b11", real=True
    )
    dx = x1 - x0
    dy = y1 - y0
    B = sp.Matrix([[b00, b01], [b10, b11]])
    delta = sp.Matrix([dx, dy])
    metric_segment_squared = (B * delta).dot(B * delta)
    xa = (1 - a) * x0 + a * x1
    ya = (1 - a) * y0 + a * y1
    partial_delta = sp.Matrix([xa - x0, ya - y0])
    metric_partial_squared = (B * partial_delta).dot(B * partial_delta)
    require_zero(
        "pullback_metric_linear_segment_fraction",
        metric_partial_squared - a**2 * metric_segment_squared,
    )

    G = B.T * B
    require_zero(
        "pullback_metric_equals_jacobian_gram",
        metric_segment_squared - (delta.T * G * delta)[0],
    )
    p0, p1 = sp.symbols("p0 p1", real=True)
    P = sp.diag(p0, p1)
    selected_metric_segment_squared = (P * B * delta).dot(P * B * delta)
    selected_gram = B.T * P.T * P * B
    require_zero(
        "active_selector_pullback_metric",
        selected_metric_segment_squared - (delta.T * selected_gram * delta)[0],
    )

    s0, st, ell = sp.symbols("s0 st ell", real=True, nonzero=True)
    alpha = (st - s0) / ell
    require_zero("arc_lookup_alpha_identity", s0 + alpha * ell - st)

    m, px0, px1 = sp.symbols("m px0 px1", real=True)
    mass_weighted_delta_squared = (sp.sqrt(m) * (px1 - px0)) ** 2
    diagonal_mass_metric_delta_squared = m * (px1 - px0) ** 2
    require_zero(
        "mass_weighted_coordinate_is_diagonal_metric",
        mass_weighted_delta_squared - diagonal_mass_metric_delta_squared,
    )
    sx, sy, d1x, d1y, wx, wy, delta_trust = sp.symbols(
        "sx sy d1x d1y wx wy delta_trust", real=True
    )
    trust_step = sp.Matrix([sx + d1x, sy + d1y])
    W = sp.diag(wx, wy)
    weighted_constraint = (W * trust_step).dot(W * trust_step)
    gram_constraint = (trust_step.T * (W.T * W) * trust_step)[0]
    require_zero(
        "irc_trust_constraint_is_weighted_metric_ball",
        weighted_constraint - gram_constraint,
    )

    ax0, ax1, alpha = sp.symbols("ax0 ax1 alpha", real=True)
    line_point = ax0 + alpha * (ax1 - ax0)
    require_zero(
        "trust_line_projection_is_collinear",
        (line_point - ax0) - alpha * (ax1 - ax0),
    )
    require_zero(
        "trust_line_projection_endpoint_identity",
        (line_point.subs(alpha, 1) - ax1) +
        (line_point.subs(alpha, 0) - ax0),
    )
    ux, uy, radius = sp.symbols("ux uy radius", real=True, nonzero=True)
    step_sq = ux**2 + uy**2
    alpha_boundary = radius / sp.sqrt(step_sq)
    projected_step = alpha_boundary * sp.Matrix([ux, uy])
    require_zero(
        "trust_boundary_projection_saturates_ball",
        projected_step.dot(projected_step) - radius**2,
    )
    u1x, u1y, u2x, u2y = sp.symbols("u1x u1y u2x u2y", real=True)
    alpha1 = radius / sp.sqrt(u1x**2 + u1y**2)
    alpha2 = radius / sp.sqrt(u2x**2 + u2y**2)
    p1 = alpha1 * sp.Matrix([u1x, u1y])
    p2 = alpha2 * sp.Matrix([u2x, u2y])
    require_zero(
        "band_projection_is_imagewise_metric_product",
        (p1.dot(p1) - radius**2) + (p2.dot(p2) - radius**2),
    )

    ax, ay, az, bx, by, bz = sp.symbols("ax ay az bx by bz", real=True)
    rx = bx - ax
    ry = by - ay
    rz = bz - az
    r = sp.sqrt(rx**2 + ry**2 + rz**2)
    q = 1 / r
    for name, coord, expected in [
        ("inverse_distance_grad_ax", ax, rx / r**3),
        ("inverse_distance_grad_ay", ay, ry / r**3),
        ("inverse_distance_grad_az", az, rz / r**3),
        ("inverse_distance_grad_bx", bx, -rx / r**3),
        ("inverse_distance_grad_by", by, -ry / r**3),
        ("inverse_distance_grad_bz", bz, -rz / r**3),
    ]:
        require_zero(name, sp.diff(q, coord) - expected)

    dax, day, daz, dbx, dby, dbz = sp.symbols(
        "dax day daz dbx dby dbz", real=True
    )
    row = sp.Matrix(
        [rx / r**3, ry / r**3, rz / r**3, -rx / r**3, -ry / r**3, -rz / r**3]
    )
    frozen_pair_delta = sp.Matrix([0, 0, 0, 0, 0, 0])
    require_zero(
        "frozen_frozen_inverse_distance_row_contributes_zero",
        row.dot(frozen_pair_delta),
    )
    moving_pair_delta = sp.Matrix([dax, day, daz, dbx, dby, dbz])
    selector = sp.diag(1, 1, 1, 1, 1, 1)
    require_zero(
        "moving_pair_selector_leaves_inverse_distance_row",
        row.dot(selector * moving_pair_delta) - row.dot(moving_pair_delta),
    )

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
