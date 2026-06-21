#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the lexicographic GP-OIE oracle-selector priority."""

from __future__ import annotations

import sympy as sp


def require_true(name: str, expr: sp.Boolean) -> None:
    residual = sp.simplify_logic(expr, form="cnf")
    if residual is not sp.true:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: true")


def main() -> None:
    rejected, current, frozen, variance = sp.symbols(
        "rejected current frozen variance", boolean=True
    )
    ci_only, refiner, current_missing = sp.symbols(
        "ci_only refiner current_missing", boolean=True
    )

    select_rejected = rejected
    select_current = ~rejected & current
    select_frozen = ~rejected & ~current & frozen
    select_variance = ~rejected & ~current & ~frozen & variance
    append_current_secondary = (
        rejected & current & ci_only & ~refiner & current_missing
    )

    require_true(
        "rejected_proposal_dominates_current_chain_priority",
        sp.Implies(rejected & current, select_rejected & ~select_current),
    )
    require_true(
        "rejected_proposal_dominates_frozen_sweep",
        sp.Implies(rejected & frozen, select_rejected & ~select_frozen),
    )
    require_true(
        "rejected_proposal_dominates_variance",
        sp.Implies(rejected & variance, select_rejected & ~select_variance),
    )
    require_true(
        "current_priority_survives_without_rejected_proposal",
        sp.Implies(~rejected & current, select_current),
    )
    require_true(
        "selector_arms_are_pairwise_disjoint",
        ~(
            (select_rejected & select_current)
            | (select_rejected & select_frozen)
            | (select_rejected & select_variance)
            | (select_current & select_frozen)
            | (select_current & select_variance)
            | (select_frozen & select_variance)
        ),
    )
    require_true(
        "ci_only_secondary_keeps_rejected_primary",
        sp.Implies(append_current_secondary, select_rejected),
    )
    require_true(
        "ci_only_secondary_requires_missing_current_data",
        sp.Implies(
            rejected & current & ci_only & ~refiner & ~current_missing,
            ~append_current_secondary,
        ),
    )
    require_true(
        "ci_only_secondary_disabled_with_saddle_refiner",
        sp.Implies(
            rejected & current & ci_only & refiner & current_missing,
            ~append_current_secondary,
        ),
    )

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
