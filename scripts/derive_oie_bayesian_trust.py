#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the scale-free Bayesian trust certificate for GP-OIE drift."""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def main() -> None:
    drift, trust, variance, variance_tol = sp.symbols(
        "drift trust variance variance_tol", positive=True
    )
    s_distance, s_energy = sp.symbols("s_distance s_energy", positive=True)

    drift_deficit = drift / trust
    posterior_deficit = variance / variance_tol
    reject_deficit = sp.Min(drift_deficit, posterior_deficit)

    scaled_drift_deficit = (s_distance * drift) / (s_distance * trust)
    scaled_posterior_deficit = (s_energy**2 * variance) / (
        s_energy**2 * variance_tol
    )
    scaled_reject_deficit = sp.Min(
        scaled_drift_deficit, scaled_posterior_deficit
    )

    require_zero("drift_deficit_unit_invariant", scaled_drift_deficit - drift_deficit)
    require_zero(
        "posterior_deficit_unit_invariant",
        scaled_posterior_deficit - posterior_deficit,
    )
    require_zero(
        "joint_reject_deficit_unit_invariant",
        scaled_reject_deficit - reject_deficit,
    )

    require_zero(
        "posterior_certificate_accepts_any_geometric_drift",
        reject_deficit.subs(variance, variance_tol) - sp.Min(drift_deficit, 1),
    )
    require_zero(
        "geometric_certificate_accepts_any_posterior_variance",
        reject_deficit.subs(drift, trust) - sp.Min(1, posterior_deficit),
    )

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
