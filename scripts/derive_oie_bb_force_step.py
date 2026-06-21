#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.12"]
# ///
"""Derive the GP-OIE Barzilai-Borwein true-force correction."""

import sympy as sp


def derive_scalar_bb_root_step() -> dict[str, sp.Expr]:
    x_prev, x_cur, x_star, k = sp.symbols(
        "x_prev x_cur x_star k", positive=True
    )
    force_prev = -k * (x_prev - x_star)
    force_cur = -k * (x_cur - x_star)
    s = x_cur - x_prev
    dforce = force_cur - force_prev
    alpha = sp.simplify(s**2 / (-s * dforce))
    x_next = sp.simplify(x_cur + alpha * force_cur)
    return {
        "alpha": alpha,
        "root_residual": sp.simplify(x_next - x_star),
    }


def main() -> None:
    proof = derive_scalar_bb_root_step()
    if sp.simplify(proof["alpha"] - 1 / sp.symbols("k", positive=True)) != 0:
        raise SystemExit("BB inverse curvature is not exact for scalar linear force")
    if proof["root_residual"] != 0:
        raise SystemExit("BB true-force step does not reach the scalar root")
    f_cur, conv_tol, unit = sp.symbols("f_cur conv_tol unit", positive=True)
    nonconvergence_ratio = f_cur / conv_tol
    scaled_ratio = (unit * f_cur) / (unit * conv_tol)
    if sp.simplify(scaled_ratio - nonconvergence_ratio) != 0:
        raise SystemExit("true-force nonconvergence trigger is not unit-invariant")
    print("GP-OIE BB true-force correction reaches scalar linear root")


if __name__ == "__main__":
    main()
