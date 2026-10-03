#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Symbolic checks for the OIE best-climb restart decision."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main() -> None:
    best_force, force_delta, tolerance, unit_scale = sp.symbols(
        "best_force force_delta tolerance unit_scale", positive=True
    )
    latest_force = best_force + force_delta

    force_loss_best = best_force / tolerance
    force_loss_latest = latest_force / tolerance

    scaled_loss_best = (unit_scale * best_force) / (unit_scale * tolerance)
    assert sp.simplify(scaled_loss_best - force_loss_best) == 0

    dominance_gap = sp.simplify(force_loss_latest - force_loss_best)
    assert sp.simplify(dominance_gap - force_delta / tolerance) == 0

    expected_exact_loss = sp.integrate(
        force_loss_best * sp.DiracDelta(sp.Symbol("f") - best_force),
        (sp.Symbol("f"), 0, sp.oo),
    )
    assert sp.simplify(expected_exact_loss - force_loss_best) == 0


if __name__ == "__main__":
    main()
