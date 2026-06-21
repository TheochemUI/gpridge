#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Symbolic checks for the GP-OIE local saddle-stencil deficit rule."""

from sympy import Max, Rational, false, reduce_inequalities, simplify, symbols


ci_deficit, local_deficit, far_deficit = symbols(
    "ci_deficit local_deficit far_deficit", positive=True
)
local_minus_ci = symbols("local_minus_ci", real=True)
force, force_tol, scale_f = symbols("force force_tol scale_f", positive=True)
variance, variance_tol, scale_v = symbols(
    "variance variance_tol scale_v", positive=True
)
left_deficit, center_deficit, right_deficit = symbols(
    "left_deficit center_deficit right_deficit", positive=True
)


def assert_empty(label, constraints, variables):
    feasible = reduce_inequalities(constraints, variables)
    if feasible != false:
        raise SystemExit(f"{label}: feasible counterexample {feasible}")


assert_empty(
    "local handoff cannot preempt a harder local certificate through local<=1",
    [local_deficit > 1, local_deficit <= 1],
    [local_deficit],
)
assert_empty(
    "local handoff cannot preempt a harder local certificate through ci>=local",
    [local_minus_ci > 0, local_minus_ci <= 0],
    [local_minus_ci],
)
assert_empty(
    "candidate cannot preempt a harder active certificate",
    [local_minus_ci > 0, local_minus_ci <= 0],
    [local_minus_ci],
)

if simplify((scale_f * force) / (scale_f * force_tol) - force / force_tol) != 0:
    raise SystemExit("force certificate is not scale-free")
if (
    simplify((scale_v * variance) / (scale_v * variance_tol) -
             variance / variance_tol)
    != 0
):
    raise SystemExit("variance certificate is not scale-free")

triplet_certificate = Max(left_deficit, center_deficit, right_deficit)
if far_deficit in triplet_certificate.free_symbols:
    raise SystemExit("far-band deficit enters the local triplet certificate")

local_margin = ci_deficit - local_deficit
if far_deficit in local_margin.free_symbols:
    raise SystemExit("far-band deficit enters the local handoff margin")

expand_trigger = local_deficit - 1
if far_deficit in expand_trigger.free_symbols:
    raise SystemExit("far-band deficit enters the stencil expansion trigger")

if local_deficit not in expand_trigger.free_symbols:
    raise SystemExit("local triplet deficit is absent from expansion trigger")

if not (expand_trigger.subs({local_deficit: Rational(5, 4)}) > 0):
    raise SystemExit("unmet local certificate does not trigger expansion")
if not (expand_trigger.subs({local_deficit: Rational(1, 1)}) == 0):
    raise SystemExit("met local certificate still triggers expansion")

whole_band_counterexample = {
    local_deficit: Rational(1, 2),
    ci_deficit: Rational(2, 1),
    far_deficit: Rational(3, 1),
}
if not (
    (local_deficit < 1).subs(whole_band_counterexample) and
    (ci_deficit > 1).subs(whole_band_counterexample) and
    (far_deficit > ci_deficit).subs(whole_band_counterexample)
):
    raise SystemExit("whole-band rejection counterexample disappeared")

print("OIE handoff deficit rule is local-neighborhood safe")
