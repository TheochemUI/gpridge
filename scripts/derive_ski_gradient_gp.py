#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Symbolic shape checks for SKI with derivative observations.

Structured kernel interpolation (Wilson-Nickisch, PMLR v37:1775-1784,
arXiv:1503.01057) approximates a base kernel by

    K_xx ~= W K_uu W^T

where W maps data locations to inducing-grid interpolation weights. For a
gradient-enhanced GP, derivative rows must differentiate the interpolation
operator and the kernel consistently:

    K_{x, dx'} ~= W K_uu (dW')^T
    K_{dx, dx'} ~= dW K_uu (dW')^T

The checks here derive that block structure from a one-dimensional linear
interpolation basis. This is the right algebraic shape for any later SKI
prototype: sparse W/dW blocks around inducing points, an SPD inducing-grid
kernel, and derivative observations entering through dW rather than through
finite differences of predicted forces.

Run with:

    uv run scripts/derive_ski_gradient_gp.py
"""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def require_zero_matrix(name: str, expr: sp.MatrixBase) -> None:
    for i in range(expr.rows):
        for j in range(expr.cols):
            require_zero(f"{name}[{i},{j}]", expr[i, j])


def linear_weight(u: sp.Symbol, left: sp.Symbol, right: sp.Symbol) -> sp.Expr:
    return sp.simplify((right - u) / (right - left))


def check_energy_derivative_blocks() -> None:
    x, xp, u0, u1, v0, v1 = sp.symbols("x xp u0 u1 v0 v1", real=True)
    k00, k01, k10, k11 = sp.symbols("k00 k01 k10 k11", real=True)

    wx0 = linear_weight(x, u0, u1)
    wx1 = 1 - wx0
    wp0 = linear_weight(xp, v0, v1)
    wp1 = 1 - wp0
    W = sp.Matrix([[wx0, wx1]])
    Wp = sp.Matrix([[wp0, wp1]])
    dW = W.diff(x)
    dWp = Wp.diff(xp)
    Kuu = sp.Matrix([[k00, k01], [k10, k11]])

    k_ski = (W * Kuu * Wp.T)[0]
    k_x_dxprime = sp.diff(k_ski, xp)
    k_dx_dxprime = sp.diff(k_ski, x, xp)

    require_zero(
        "energy_derivative_block",
        k_x_dxprime - (W * Kuu * dWp.T)[0],
    )
    require_zero(
        "derivative_derivative_block",
        k_dx_dxprime - (dW * Kuu * dWp.T)[0],
    )


def check_block_psd_shape() -> None:
    """Combined energy/derivative interpolation has PSD covariance if Kuu is SPD."""
    a, b, c = sp.symbols("a b c", real=True)
    z0, z1, z2, z3 = sp.symbols("z0 z1 z2 z3", real=True)
    w0, w1, dw0, dw1 = sp.symbols("w0 w1 dw0 dw1", real=True)

    Kuu = sp.Matrix([[a, b], [b, c]])
    B = sp.Matrix([[w0, w1], [dw0, dw1]])
    Kobs = B * Kuu * B.T
    z = sp.Matrix([z0, z1])
    lifted = B.T * z

    require_zero(
        "block_psd_quadratic_form", (z.T * Kobs * z)[0] - (lifted.T * Kuu * lifted)[0]
    )

    # The force/gradient observation block is just another row family in B.
    # For multiple Cartesian dimensions, stack one dW row per derivative
    # component; the PSD proof is unchanged because Kobs = B Kuu B^T.
    B4 = sp.Matrix([[w0, w1], [dw0, dw1], [w1, w0], [dw1, dw0]])
    z4 = sp.Matrix([z0, z1, z2, z3])
    require_zero(
        "stacked_derivative_rows_psd_shape",
        (z4.T * B4 * Kuu * B4.T * z4)[0] - ((B4.T * z4).T * Kuu * (B4.T * z4))[0],
    )


if __name__ == "__main__":
    check_energy_derivative_blocks()
    check_block_psd_shape()
