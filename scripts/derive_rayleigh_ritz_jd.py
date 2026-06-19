#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the Rayleigh-Ritz/Jacobi-Davidson identities used by C++ tests."""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def main() -> None:
    a, b, d, theta, alpha, t1, t2, u1, u2, r1, r2 = sp.symbols(
        "a b d theta alpha t1 t2 u1 u2 r1 r2", real=True
    )
    A = sp.Matrix([[a, b], [b, d]])
    u = sp.Matrix([u1, u2])
    t = sp.Matrix([t1, t2])
    r = sp.Matrix([r1, r2])
    I = sp.eye(2)

    kkt_stationarity = (A - theta * I) * t + alpha * u + r
    kkt_constraint = (u.T * t)[0]
    u_norm_sq = (u.T * u)[0]
    Pperp = I - u * u.T / u_norm_sq

    projected_equation = Pperp * ((A - theta * I) * t + r)
    for i in range(2):
        require_zero(
            f"jd_projected_equation_{i}",
            projected_equation[i]
            - (Pperp * kkt_stationarity)[i],
        )
    require_zero("jd_orthogonality_constraint", kkt_constraint - u.dot(t))

    x, y, lam = sp.symbols("x y lam", real=True)
    v11, v12, v21, v22 = sp.symbols("v11 v12 v21 v22", real=True)
    V = sp.Matrix([[v11, v12], [v21, v22]])
    yvec = sp.Matrix([x, y])
    T = V.T * A * V
    ritz_residual = V.T * (A * V * yvec - lam * V * yvec)
    G = V.T * V
    galerkin = (T - lam * G) * yvec
    for i in range(2):
        require_zero(f"ritz_galerkin_residual_{i}",
                     ritz_residual[i] - galerkin[i])

    lam1, lam2, phi = sp.symbols("lam1 lam2 phi", real=True)
    A2 = sp.diag(lam1, lam2)
    q = sp.Matrix([sp.cos(phi), sp.sin(phi)])
    rq = (q.T * A2 * q)[0]
    residual = A2 * q - rq * q
    require_zero(
        "two_mode_residual_norm_squared",
        (residual.T * residual)[0]
        - (lam2 - lam1) ** 2 * sp.sin(phi) ** 2 * sp.cos(phi) ** 2,
    )
    require_zero(
        "two_mode_residual_gap_ratio_squared",
        (residual.T * residual)[0] / (lam2 - lam1) ** 2
        - sp.sin(phi) ** 2 * sp.cos(phi) ** 2,
    )

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
