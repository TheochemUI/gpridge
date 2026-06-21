#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive checks for Sella-style internal-coordinate GP priors."""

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
    ax, ay, az, bx, by, bz = sp.symbols("ax ay az bx by bz", real=True)
    dax, day, daz, dbx, dby, dbz = sp.symbols(
        "dax day daz dbx dby dbz", real=True
    )
    s1, s2 = sp.symbols("s1 s2", positive=True)
    q1, q2, q1r, q2r = sp.symbols("q1 q2 q1r q2r", real=True)
    c11, c12, c22 = sp.symbols("c11 c12 c22", real=True)
    xi, xj, xk, shift = sp.symbols("xi xj xk shift", real=True)
    scale = sp.symbols("scale", positive=True)

    d = sp.Matrix([bx - ax, by - ay, bz - az])
    r = sp.sqrt(d.dot(d))
    variables = [ax, ay, az, bx, by, bz]
    bond_grad = [sp.diff(r, v) for v in variables]
    expected_bond_grad = [
        (ax - bx) / r,
        (ay - by) / r,
        (az - bz) / r,
        (bx - ax) / r,
        (by - ay) / r,
        (bz - az) / r,
    ]
    for idx, (got, want) in enumerate(zip(bond_grad, expected_bond_grad)):
        require_zero(f"bond_gradient_component_{idx}", got - want)

    delta = sp.Matrix([dax, day, daz, dbx, dby, dbz])
    first_order_bond = sp.Matrix(bond_grad).dot(delta)
    q_target = r + first_order_bond
    require_zero(
        "linearized_internal_target",
        q_target - r - sp.Matrix(bond_grad).dot(delta),
    )

    q = sp.Matrix([q1, q2])
    qref = sp.Matrix([q1r, q2r])
    Sigma = sp.diag(s1**2, s2**2)
    D = sp.diag(c11, c22)
    residual = (q - qref).T * Sigma.inv() * (q - qref)
    scaled_residual = (
        (D * q - D * qref).T * (D * Sigma * D).inv() * (D * q - D * qref)
    )
    require_zero("gaussian_internal_prior_scale_invariance",
                 residual[0] - scaled_residual[0])

    C = sp.Matrix([[1, 1, 0], [0, 0, 1]])
    Ufree = sp.Matrix([[1], [-1], [0]]) / sp.sqrt(2)
    P = Ufree * Ufree.T
    require_true("constraint_basis_is_nullspace", sp.Eq(C * Ufree, sp.zeros(2, 1)))
    require_true("constraint_projector_is_idempotent", sp.Eq(P * P, P))

    gabriel_margin = (xk - (xi + xj) / 2) ** 2 - (xj - xi) ** 2 / 4
    xi_scaled = scale * xi + shift
    xj_scaled = scale * xj + shift
    xk_scaled = scale * xk + shift
    gabriel_margin_scaled = (
        xk_scaled - (xi_scaled + xj_scaled) / 2
    ) ** 2 - (xj_scaled - xi_scaled) ** 2 / 4
    require_zero(
        "gabriel_margin_scale_translation_equivariance",
        gabriel_margin_scaled - scale**2 * gabriel_margin,
    )

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
