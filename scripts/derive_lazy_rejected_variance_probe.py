#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the lazy rejected-proposal variance probe used by GP-OIE."""

from __future__ import annotations

import sympy as sp


def prove_unsat(expr: sp.Boolean) -> None:
    witness = sp.satisfiable(expr, all_models=False)
    if witness is not False:
        raise AssertionError(f"expected unsat, got witness {witness}")


def main() -> None:
    certified, drift = sp.symbols("certified drift")

    target_needed = sp.Not(certified)
    variance_live = sp.And(sp.Not(certified), sp.Not(drift))
    lazy_probe = sp.And(target_needed, sp.Not(drift))

    prove_unsat(sp.Xor(lazy_probe, variance_live))
    prove_unsat(sp.And(lazy_probe, sp.Not(target_needed)))
    prove_unsat(sp.And(certified, lazy_probe))
    prove_unsat(sp.And(sp.Not(certified), drift, lazy_probe))
    prove_unsat(sp.And(sp.Not(certified), sp.Not(drift), sp.Not(lazy_probe)))

    target_has_no_variance_dependency = sp.Or(certified, drift)
    prove_unsat(sp.And(target_has_no_variance_dependency, lazy_probe))

    print("Rejected-proposal variance probe is lazy-acquisition safe")


if __name__ == "__main__":
    main()
