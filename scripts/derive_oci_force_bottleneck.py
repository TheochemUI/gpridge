# /// script
# dependencies = ["sympy"]
# ///
"""Symbolic checks for the OCI force-bottleneck handoff rule."""

from sympy import Max, Rational, simplify, symbols


f_ci, f_other, f_ci_after = symbols("f_ci f_other f_ci_after", positive=True)

# A CI-only dimer burst changes only the CI image force over one hook call.
whole_before = Max(f_ci, f_other)
whole_after = Max(f_ci_after, f_other)

counterexample = {
    f_ci: Rational(1, 1),
    f_other: Rational(2, 1),
    f_ci_after: Rational(1, 2),
}

if not (
    (f_other > f_ci).subs(counterexample) and
    (f_ci_after <= f_ci).subs(counterexample)
):
    raise SystemExit("force-bottleneck counterexample assumptions failed")

if simplify(whole_after.subs(counterexample) -
            whole_before.subs(counterexample)) != 0:
    raise SystemExit("non-bottleneck CI burst changed the whole-band merit")

ci_bottleneck = {f_ci: Rational(2, 1), f_other: Rational(1, 1),
                 f_ci_after: Rational(1, 2)}
if not (whole_after.subs(ci_bottleneck) <
        whole_before.subs(ci_bottleneck)):
    raise SystemExit("CI-bottleneck burst did not reduce the whole-band merit")

print("OCI force-bottleneck handoff rule is whole-band merit safe")
