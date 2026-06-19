#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the L-BFGS trust-cap history invariant.

For the NEB force convention the optimizer applies ``x <- x + p`` where
``p = H_k^{-1} F`` and ``F = -grad``. If ``H_k^{-1}`` is positive
definite, clipping ``p`` to a trust boundary multiplies it by a positive
scalar and preserves descent. On a local quadratic, the accepted clipped step
also gives the exact Rayleigh/BB curvature ``(s.y)/(s.s)``. Clearing that
positive-curvature history is therefore not implied by the trust cap.
"""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def main() -> None:
    h, x, alpha, delta = sp.symbols("h x alpha delta", positive=True)

    force = -h * x
    unbounded_step = alpha * force
    clipped_step = delta * sp.sign(unbounded_step)

    descent_measure = force * clipped_step
    require_zero(
        "trust_cap_preserves_force_direction",
        descent_measure - delta * h * x,
    )

    s = clipped_step
    force_next = -h * (x + s)
    y = force - force_next
    rayleigh_curvature = sp.simplify(s * y / (s * s))
    require_zero("clipped_quadratic_secant_curvature", rayleigh_curvature - h)

    bb_inverse = sp.simplify(s * s / (s * y))
    require_zero("clipped_quadratic_bb_inverse", bb_inverse - 1 / h)

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
