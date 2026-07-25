#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.12"]
# ///
"""Symbolic checks for anchor-preserving NEB reparameterization."""

import sympy as sp


s0, sa, sN = sp.symbols("s0 sa sN", real=True)
a, n = sp.symbols("a n", integer=True, positive=True)
j_left, j_right = sp.symbols("j_left j_right", integer=True, positive=True)

h_left = (sa - s0) / a
h_right = (sN - sa) / (n - a)

left_target = s0 + j_left * h_left
right_target = sa + (j_right - a) * h_right

checks = {
    "left endpoint fixed": sp.simplify(left_target.subs(j_left, 0) - s0),
    "anchor fixed from left": sp.simplify(left_target.subs(j_left, a) - sa),
    "anchor fixed from right": sp.simplify(right_target.subs(j_right, a) - sa),
    "right endpoint fixed": sp.simplify(right_target.subs(j_right, n) - sN),
}

failed = [name for name, expr in checks.items() if expr != 0]
if failed:
    raise SystemExit(f"anchored reparameterization invariant failed: {failed}")

scale = sp.symbols("scale", positive=True)
scaled_h_left = ((scale * sa) - (scale * s0)) / a
scaled_h_right = ((scale * sN) - (scale * sa)) / (n - a)
if sp.simplify(scaled_h_left / h_left - scale) != 0:
    raise SystemExit("left subchain spacing is not scale covariant")
if sp.simplify(scaled_h_right / h_right - scale) != 0:
    raise SystemExit("right subchain spacing is not scale covariant")

print("Anchored NEB reparameterization preserves endpoints and saddle anchor")
