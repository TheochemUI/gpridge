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
    rejected, current, refiner, frozen, variance = sp.symbols(
        "rejected current refiner frozen variance", boolean=True
    )
    rejected_deficit, current_deficit, unit = sp.symbols(
        "rejected_deficit current_deficit unit", positive=True
    )
    current_dominates_rejected = current_deficit > rejected_deficit

    select_current = current & (
        ~rejected | (refiner & current_dominates_rejected)
    )
    select_rejected = rejected & ~select_current
    select_frozen = ~rejected & ~current & frozen
    select_variance = ~rejected & ~current & ~frozen & variance

    require_true(
        "current_chain_preempts_lower_deficit_rejected_proposal",
        sp.Implies(
            rejected & current & refiner & current_dominates_rejected,
            select_current & ~select_rejected,
        ),
    )
    require_true(
        "rejected_proposal_keeps_priority_without_saddle_refiner",
        sp.Implies(
            rejected & current & ~refiner & current_dominates_rejected,
            select_rejected & ~select_current,
        ),
    )
    require_true(
        "rejected_proposal_keeps_equal_or_larger_deficit_priority",
        sp.Implies(
            rejected & current & ~current_dominates_rejected,
            select_rejected & ~select_current,
        ),
    )
    require_true(
        "rejected_proposal_dominates_frozen_sweep",
        sp.Implies(
            rejected & frozen & ~(current & current_dominates_rejected),
            select_rejected & ~select_frozen,
        ),
    )
    require_true(
        "rejected_proposal_dominates_variance",
        sp.Implies(
            rejected & variance & ~(current & current_dominates_rejected),
            select_rejected & ~select_variance,
        ),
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
    scaled_current = (unit * current_deficit) / (unit * rejected_deficit)
    unscaled_current = current_deficit / rejected_deficit
    if sp.simplify(scaled_current - unscaled_current) != 0:
        raise AssertionError("deficit dominance is not unit-invariant")

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
