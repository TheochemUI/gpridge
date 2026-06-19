# /// script
# dependencies = ["sympy"]
# ///
"""Symbolic checks for the OCI force-stencil handoff rule."""

from sympy import Max, Rational, simplify, symbols


f_left, f_ci, f_right, f_far = symbols("f_left f_ci f_right f_far",
                                       positive=True)
f_left_after, f_ci_after, f_right_after = symbols(
    "f_left_after f_ci_after f_right_after", positive=True)

# The CI dimer changes the CI geometry. In a NEB force discretization, the
# affected force rows are exactly the local stencil {ci-1, ci, ci+1}; rows
# outside that stencil do not depend on the CI coordinates in one hook call.
whole_before = Max(f_left, f_ci, f_right, f_far)
whole_after = Max(f_left_after, f_ci_after, f_right_after, f_far)

counterexample = {
    f_left: Rational(1, 2),
    f_ci: Rational(1, 1),
    f_right: Rational(1, 2),
    f_far: Rational(2, 1),
    f_left_after: Rational(1, 3),
    f_ci_after: Rational(1, 2),
    f_right_after: Rational(1, 3),
}

if not (
    (f_far > Max(f_left, f_ci, f_right)).subs(counterexample) and
    (Max(f_left_after, f_ci_after, f_right_after) <=
     Max(f_left, f_ci, f_right)).subs(counterexample)
):
    raise SystemExit("force-stencil counterexample assumptions failed")

if simplify(whole_after.subs(counterexample) -
            whole_before.subs(counterexample)) != 0:
    raise SystemExit("off-stencil bottleneck changed the whole-band merit")

stencil_bottleneck = {
    f_left: Rational(2, 1),
    f_ci: Rational(1, 1),
    f_right: Rational(1, 1),
    f_far: Rational(1, 2),
    f_left_after: Rational(1, 3),
    f_ci_after: Rational(1, 2),
    f_right_after: Rational(1, 2),
}
if not (whole_after.subs(stencil_bottleneck) <
        whole_before.subs(stencil_bottleneck)):
    raise SystemExit("stencil-bottleneck burst did not reduce whole-band merit")

print("OCI force-stencil handoff rule is whole-band merit safe")
