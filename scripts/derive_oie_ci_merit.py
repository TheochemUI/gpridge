#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.12"]
# ///
"""Symbolic check for the GP-OIE CI-only restart merit."""

import sympy as sp


def derive_ci_only_restart_merit() -> dict[str, sp.Expr]:
    ci_force, ci_drop, band_gap, band_rise = sp.symbols(
        "ci_force ci_drop band_gap band_rise", positive=True
    )
    force_scale = sp.symbols("force_scale", positive=True)

    ci_old = ci_force + ci_drop
    ci_new = ci_force
    band_old = ci_old + band_gap
    band_new = band_old + band_rise

    ci_merit_delta = sp.simplify(ci_new - ci_old)
    band_merit_delta = sp.simplify(band_new - band_old)

    scaled_ci_delta = sp.simplify(
        (force_scale * ci_new - force_scale * ci_old)
        - force_scale * ci_merit_delta
    )
    scaled_band_delta = sp.simplify(
        (force_scale * band_new - force_scale * band_old)
        - force_scale * band_merit_delta
    )

    return {
        "ci_merit_delta": ci_merit_delta,
        "band_merit_delta": band_merit_delta,
        "scaled_ci_delta": scaled_ci_delta,
        "scaled_band_delta": scaled_band_delta,
    }


def main() -> None:
    proof = derive_ci_only_restart_merit()
    if not proof["ci_merit_delta"].is_negative:
        raise SystemExit("CI-only merit is not monotone under CI force decrease")
    if not proof["band_merit_delta"].is_positive:
        raise SystemExit("band maximum cannot witness the counterexample")
    if proof["scaled_ci_delta"] != 0:
        raise SystemExit("CI-only merit is not force-scale invariant")
    if proof["scaled_band_delta"] != 0:
        raise SystemExit("band maximum delta is not force-scale invariant")
    print("GP-OIE CI-only restart merit matches the convergence projection")


if __name__ == "__main__":
    main()
