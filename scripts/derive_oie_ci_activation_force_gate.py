#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Symbolic checks for GP-OIE climbing-image activation.

The eOn-style activation certificate is a force inequality:

    F_current < max(F_abs, rho * F0)

where F_current is a current true-force certificate, F0 is the initial
true-force baseline, F_abs is the absolute CI threshold, and rho is the
relative threshold. An additional independent outer-iteration latch is not a
force or uncertainty certificate and can reject a state that already satisfies
the physical activation inequality.
"""

from __future__ import annotations

import sympy as sp


def require(name: str, condition) -> None:
    if condition is not True and not bool(condition):
        raise AssertionError(f"{name} FAILED ({condition})")
    print(f"{name}: ok")


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def main() -> None:
    f, f0, f_abs, rho, s_force = sp.symbols(
        "f f0 f_abs rho s_force", positive=True
    )
    outer, n_min = sp.symbols("outer n_min", integer=True, nonnegative=True)

    threshold = sp.Max(f_abs, rho * f0)
    threshold_abs_case = f_abs
    threshold_rel_case = rho * f0

    require_zero(
        "force_gate_unit_invariant_abs_case",
        (s_force * f) / (s_force * threshold_abs_case)
        - f / threshold_abs_case,
    )
    require_zero(
        "force_gate_unit_invariant_relative_case",
        (s_force * f) / (s_force * threshold_rel_case)
        - f / threshold_rel_case,
    )

    force_gate = f < threshold
    latch_gate = sp.And(outer >= n_min, force_gate)

    witness = {
        f: sp.Rational(1, 2),
        f0: sp.Integer(10),
        f_abs: sp.Integer(1),
        rho: sp.Rational(1, 5),
        outer: sp.Integer(0),
        n_min: sp.Integer(1),
    }
    require("force_gate_accepts_witness", bool(force_gate.subs(witness)))
    require(
        "outer_latch_rejects_force_certified_witness",
        not bool(latch_gate.subs(witness)),
    )

    variance, unc_tol, s_energy = sp.symbols(
        "variance unc_tol s_energy", positive=True
    )
    variance_deficit = variance / unc_tol
    scaled_variance_deficit = (s_energy**2 * variance) / (
        s_energy**2 * unc_tol
    )
    require_zero(
        "variance_deficit_unit_invariant",
        scaled_variance_deficit - variance_deficit,
    )

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
