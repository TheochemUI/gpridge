#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the scale-free OIE certificate-deficit selector."""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def main() -> None:
    ci_force, conv_tol, ci_var, unc_tol = sp.symbols(
        "ci_force conv_tol ci_var unc_tol", positive=True
    )
    non_ci_force, max_var = sp.symbols("non_ci_force max_var", positive=True)
    s_force, s_energy = sp.symbols("s_force s_energy", positive=True)

    ci_deficit = sp.Max(ci_force / conv_tol, ci_var / unc_tol)
    chain_deficit = sp.Max(non_ci_force / conv_tol, max_var / unc_tol)
    chain_ci_only_deficit = max_var / unc_tol
    terminal_ci_only_deficit = sp.Max(ci_force / conv_tol, ci_var / unc_tol)

    scaled_ci_deficit = sp.Max(
        (s_force * ci_force) / (s_force * conv_tol),
        (s_energy**2 * ci_var) / (s_energy**2 * unc_tol),
    )
    scaled_chain_deficit = sp.Max(
        (s_force * non_ci_force) / (s_force * conv_tol),
        (s_energy**2 * max_var) / (s_energy**2 * unc_tol),
    )
    scaled_chain_ci_only_deficit = (
        s_energy**2 * max_var
    ) / (s_energy**2 * unc_tol)
    scaled_terminal_ci_only_deficit = sp.Max(
        (s_force * ci_force) / (s_force * conv_tol),
        (s_energy**2 * ci_var) / (s_energy**2 * unc_tol),
    )

    require_zero("ci_deficit_unit_invariant", scaled_ci_deficit - ci_deficit)
    require_zero(
        "chain_deficit_unit_invariant", scaled_chain_deficit - chain_deficit
    )
    require_zero(
        "ci_only_chain_variance_invariant",
        scaled_chain_ci_only_deficit - chain_ci_only_deficit,
    )

    require_zero(
        "ci_only_excludes_non_ci_force",
        sp.diff(chain_ci_only_deficit, non_ci_force),
    )
    require_zero(
        "ci_only_keeps_variance_certificate",
        sp.diff(chain_ci_only_deficit, max_var) - 1 / unc_tol,
    )
    require_zero(
        "terminal_ci_only_unit_invariant",
        scaled_terminal_ci_only_deficit - terminal_ci_only_deficit,
    )
    require_zero(
        "terminal_ci_only_excludes_non_ci_force",
        sp.diff(terminal_ci_only_deficit, non_ci_force),
    )
    require_zero(
        "terminal_ci_only_excludes_global_variance",
        sp.diff(terminal_ci_only_deficit, max_var),
    )

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
