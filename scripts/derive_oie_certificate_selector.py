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
    candidate_force, candidate_var = sp.symbols(
        "candidate_force candidate_var", positive=True
    )
    marker_force, marker_var = sp.symbols(
        "marker_force marker_var", positive=True
    )
    non_ci_force, max_var = sp.symbols("non_ci_force max_var", positive=True)
    proposal_var, proposal_dist, trust_tol = sp.symbols(
        "proposal_var proposal_dist trust_tol", positive=True
    )
    current_deficit, rejected_deficit, gap = sp.symbols(
        "current_deficit rejected_deficit gap", positive=True
    )
    s_force, s_energy, s_dist = sp.symbols(
        "s_force s_energy s_dist", positive=True
    )

    ci_deficit = sp.Max(ci_force / conv_tol, ci_var / unc_tol)
    candidate_deficit = sp.Max(
        candidate_force / conv_tol, candidate_var / unc_tol
    )
    chain_deficit = sp.Max(non_ci_force / conv_tol, max_var / unc_tol)
    proposal_deficit = sp.Max(
        proposal_var / unc_tol, proposal_dist / trust_tol
    )
    chain_ci_only_deficit = max_var / unc_tol
    terminal_ci_only_deficit = sp.Max(ci_force / conv_tol, ci_var / unc_tol)

    scaled_ci_deficit = sp.Max(
        (s_force * ci_force) / (s_force * conv_tol),
        (s_energy**2 * ci_var) / (s_energy**2 * unc_tol),
    )
    scaled_candidate_deficit = sp.Max(
        (s_force * candidate_force) / (s_force * conv_tol),
        (s_energy**2 * candidate_var) / (s_energy**2 * unc_tol),
    )
    scaled_chain_deficit = sp.Max(
        (s_force * non_ci_force) / (s_force * conv_tol),
        (s_energy**2 * max_var) / (s_energy**2 * unc_tol),
    )
    scaled_proposal_deficit = sp.Max(
        (s_energy**2 * proposal_var) / (s_energy**2 * unc_tol),
        (s_dist * proposal_dist) / (s_dist * trust_tol),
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
        "candidate_deficit_unit_invariant",
        scaled_candidate_deficit - candidate_deficit,
    )
    require_zero(
        "candidate_deficit_excludes_marker_force",
        sp.diff(candidate_deficit, marker_force),
    )
    require_zero(
        "candidate_deficit_excludes_marker_variance",
        sp.diff(candidate_deficit, marker_var),
    )
    require_zero(
        "chain_deficit_unit_invariant", scaled_chain_deficit - chain_deficit
    )
    require_zero(
        "proposal_deficit_unit_invariant",
        scaled_proposal_deficit - proposal_deficit,
    )
    require_zero(
        "active_set_selects_current_larger_deficit",
        sp.Max(rejected_deficit + gap, rejected_deficit)
        - (rejected_deficit + gap),
    )
    require_zero(
        "active_set_selects_rejected_larger_deficit",
        sp.Max(current_deficit, current_deficit + gap)
        - (current_deficit + gap),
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
