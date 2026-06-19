#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.12"]
# ///
"""Symbolic checks for force-merit MMF recovery acceptance."""

import sympy as sp


pre_force, recovery_force, displacement, displacement_cap = sp.symbols(
    "pre_force recovery_force displacement displacement_cap", positive=True
)

merit_delta = sp.simplify(recovery_force - pre_force)
if not sp.ask(sp.Q.negative(merit_delta), sp.Q.positive(pre_force - recovery_force)):
    raise SystemExit("force-improving recovery does not reduce force merit")

bounded = sp.And(displacement > 0, displacement <= displacement_cap)
if sp.simplify(bounded.subs(displacement, displacement_cap)) != sp.true:
    raise SystemExit("closed displacement certificate rejects its boundary")

print("MMF recovery acceptance follows force merit and displacement closure")
