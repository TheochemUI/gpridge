#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the OIE posterior-dominance candidate switch rule."""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def main() -> None:
    mu_i, mu_j = sp.symbols("mu_i mu_j", real=True)
    sigma_i, sigma_j, kappa = sp.symbols(
        "sigma_i sigma_j kappa", positive=True
    )
    scale, shift = sp.symbols("scale shift", positive=True)

    incumbent_upper = mu_i + kappa * sigma_i
    challenger_lower = mu_j - kappa * sigma_j
    dominance_margin = challenger_lower - incumbent_upper

    require_zero(
        "posterior_dominance_threshold",
        dominance_margin
        - (mu_j - mu_i - kappa * (sigma_i + sigma_j)),
    )

    scaled_margin = (
        (scale * mu_j + shift) - kappa * scale * sigma_j
        - ((scale * mu_i + shift) + kappa * scale * sigma_i)
    )
    require_zero(
        "affine_energy_scale_invariance",
        scaled_margin - scale * dominance_margin,
    )

    threshold = mu_i + kappa * (sigma_i + sigma_j)
    dominance = sp.reduce_inequalities([dominance_margin > 0], [mu_j])
    overlap_or_tie = sp.reduce_inequalities([dominance_margin <= 0], [mu_j])
    if (
        sp.simplify(dominance.lhs - mu_j) != 0
        or sp.simplify(dominance.rhs - threshold) != 0
        or dominance.rel_op != ">"
    ):
        raise AssertionError(f"dominance predicate is {dominance}")
    if (
        sp.simplify(overlap_or_tie.lhs - mu_j) != 0
        or sp.simplify(overlap_or_tie.rhs - threshold) != 0
        or overlap_or_tie.rel_op != "<="
    ):
        raise AssertionError(f"overlap predicate is {overlap_or_tie}")

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
