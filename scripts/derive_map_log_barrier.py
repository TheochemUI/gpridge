#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the MAP log-barrier domain, gradient, and curvature."""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def main() -> None:
    theta, bound, lower, mu, p = sp.symbols(
        "theta bound lower mu p", positive=True
    )
    upper_gap = bound - theta
    upper_barrier = -mu * sp.log(upper_gap)

    require_zero(
        "upper_barrier_gradient",
        sp.diff(upper_barrier, theta) - mu / upper_gap,
    )
    require_zero(
        "upper_barrier_hessian",
        sp.diff(upper_barrier, theta, 2) - mu / upper_gap**2,
    )
    require_zero(
        "upper_directional_curvature",
        p**2 * sp.diff(upper_barrier, theta, 2)
        - mu * (-p) ** 2 / upper_gap**2,
    )

    lower_gap = theta - lower
    lower_barrier = -mu * sp.log(lower_gap)
    require_zero(
        "lower_barrier_gradient",
        sp.diff(lower_barrier, theta) + mu / lower_gap,
    )
    require_zero(
        "lower_barrier_hessian",
        sp.diff(lower_barrier, theta, 2) - mu / lower_gap**2,
    )
    require_zero(
        "lower_directional_curvature",
        p**2 * sp.diff(lower_barrier, theta, 2)
        - mu * p**2 / lower_gap**2,
    )

    upper_domain = sp.And(sp.Gt(upper_gap, 0), sp.Q.finite(upper_gap))
    lower_domain = sp.And(sp.Gt(lower_gap, 0), sp.Q.finite(lower_gap))
    print("upper_finite_domain:", upper_domain)
    print("lower_finite_domain:", lower_domain)
    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
