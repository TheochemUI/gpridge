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


def derive_directional_bracket_root() -> dict[str, sp.Expr]:
    phi_prev, phi_cur_abs, unit = sp.symbols(
        "phi_prev phi_cur_abs unit", positive=True
    )
    phi_cur = -phi_cur_abs
    segment_fraction = sp.simplify(phi_prev / (phi_prev - phi_cur))
    current_step_fraction = sp.simplify(segment_fraction - 1)
    scaled_segment_fraction = sp.simplify(
        (unit * phi_prev) / (unit * phi_prev - unit * phi_cur)
    )
    return {
        "segment_fraction": segment_fraction,
        "current_step_fraction": current_step_fraction,
        "scale_residual": sp.simplify(
            scaled_segment_fraction - segment_fraction
        ),
        "positive_residual": sp.simplify(
            segment_fraction - phi_prev / (phi_prev + phi_cur_abs)
        ),
        "below_one_residual": sp.simplify(
            1 - segment_fraction - phi_cur_abs / (phi_prev + phi_cur_abs)
        ),
    }


def main() -> None:
    proof = derive_scalar_bb_root_step()
    if sp.simplify(proof["alpha"] - 1 / sp.symbols("k", positive=True)) != 0:
        raise SystemExit("BB inverse curvature is not exact for scalar linear force")
    if proof["root_residual"] != 0:
        raise SystemExit("BB true-force step does not reach the scalar root")
    bracket = derive_directional_bracket_root()
    if bracket["scale_residual"] != 0:
        raise SystemExit("directional secant bracket is not unit-invariant")
    if bracket["positive_residual"] != 0:
        raise SystemExit("directional root fraction is not positive")
    if bracket["below_one_residual"] != 0:
        raise SystemExit("directional root fraction is not below one")
    f_prev, f_cur, unit = sp.symbols("f_prev f_cur unit", positive=True)
    dominance_ratio = f_cur / f_prev
    scaled_ratio = (unit * f_cur) / (unit * f_prev)
    if sp.simplify(scaled_ratio - dominance_ratio) != 0:
        raise SystemExit("true-force dominance trigger is not unit-invariant")
    print("GP-OIE BB true-force correction reaches scalar linear root")


if __name__ == "__main__":
    main()
