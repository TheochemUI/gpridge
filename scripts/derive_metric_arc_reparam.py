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

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
