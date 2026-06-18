#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the analytic HS-SVD Rayleigh quotient used for LBFGS H0."""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def quadratic_curvature_identity() -> None:
    eps = sp.symbols("eps", positive=True)
    h11, h12, h22 = sp.symbols("h11 h12 h22", real=True)
    g1, g2, u1, u2 = sp.symbols("g1 g2 u1 u2", real=True)

    H = sp.Matrix([[h11, h12], [h12, h22]])
    g = sp.Matrix([g1, g2])
    u = sp.Matrix([u1, u2])

    force0 = -g
    force_eps = -(g + eps * H * u)
    fd_curvature = ((-force_eps + force0).dot(u)) / eps
    rayleigh_curvature = (u.T * H * u)[0]

    require_zero(
        "force_difference_matches_rayleigh",
        fd_curvature - rayleigh_curvature,
    )


def band_block_curvature_identity() -> None:
    h1, h2, h3, h4 = sp.symbols("h1 h2 h3 h4", real=True)
    c1, c2 = sp.symbols("c1 c2", real=True)
    u1, u2, u3, u4 = sp.symbols("u1 u2 u3 u4", real=True)

    H1 = sp.Matrix([[h1, c1], [c1, h2]])
    H2 = sp.Matrix([[h3, c2], [c2, h4]])
    H = sp.diag(H1, H2)
    u = sp.Matrix([u1, u2, u3, u4])

    block_sum = (sp.Matrix([u1, u2]).T * H1 * sp.Matrix([u1, u2]))[0]
    block_sum += (sp.Matrix([u3, u4]).T * H2 * sp.Matrix([u3, u4]))[0]
    band_curvature = (u.T * H * u)[0]

    require_zero("band_curvature_is_image_block_sum", band_curvature - block_sum)


def positive_curvature_inverse_scale() -> None:
    kappa = sp.symbols("kappa", positive=True)
    require_zero("positive_rayleigh_inverse", kappa * (1 / kappa) - 1)


def main() -> None:
    quadratic_curvature_identity()
    band_block_curvature_identity()
    positive_curvature_inverse_scale()
    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
