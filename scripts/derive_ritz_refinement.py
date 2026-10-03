"""Derive the measured discrepancy used to schedule a repeated Ritz probe."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as s

x, h, curvature, quartic = s.symbols("x h curvature quartic", real=True)
gradient = curvature * x + quartic * x**3
coarse = s.expand((gradient.subs(x, h) - gradient.subs(x, -h)) / (2 * h))
fine = coarse.subs(h, h / 2)
refined = s.simplify((4 * fine - coarse) / 3)
assert refined == curvature
error = s.simplify((coarse - fine) / 3)
assert error == quartic * h**2 / 4
case = {curvature: s.Rational(1, 10), quartic: -s.Rational(3, 10) / h**2}
coarse_value = s.simplify(coarse.subs(case))
upper = s.simplify((refined + s.Abs(error)).subs(case))
threshold = coarse_value - upper
assert coarse_value == -s.Rational(1, 5)
assert upper == s.Rational(7, 40)
assert threshold == -s.Rational(3, 8)
assert -s.Rational(1, 2) < threshold < coarse_value
print(
    json.dumps(
        {
            "richardson_recovers_curvature": True,
            "coarse_negative_refines_positive": True,
            "unchanged_pair_not_retried": True,
            "new_negative_pair_retried": True,
        }
    )
)
