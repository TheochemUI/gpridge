"""Verify a downhill escape whose local cubic has no stationary root."""

import json

import sympy as s

f, c, b, a, t, q = s.symbols("f c b a t q", real=True)
energy = f * q + c * q**2 / 2 + b * q**3 / 6 + a * q**4 / 4
descent = energy.subs(q, -t)
assert (
    s.expand(descent - (-f * t + c * t**2 / 2 + t**3 * (3 * a * t - 2 * b) / 12)) == 0
)

# Positive residual force, negative curvature, and 3 a t <= 2 b give
# strict descent for t > 0, independently of the cubic discriminant.
example = {
    f: s.Rational(7, 1000),
    c: -s.Rational(1, 100),
    b: s.Rational(1, 5),
    a: 10,
}
discriminant = c**2 - 2 * b * f
assert discriminant.subs(example) < 0
assert s.diff(energy, q, 2).subs(example).subs(q, 0) < 0
assert descent.subs(example).subs(t, s.Rational(1, 20)) < 0
assert s.diff(energy, q).subs(example).subs(q, -s.Rational(1, 10)) < 0
assert s.diff(energy, q).subs(example).subs(q, -s.Rational(9, 100)) > 0
assert s.diff(energy, q, 2).subs(example).subs(q, -s.Rational(9, 100)) > 0

# Every saturated ray length maps to the same bounded Cartesian target.
length, speed, limit = s.symbols("length speed limit", positive=True)
component = s.symbols("component", real=True)
bounded = limit / (length * speed) * (length * component)
assert s.simplify(bounded - limit * component / speed) == 0
assert s.diff(bounded, length) == 0
print(
    json.dumps(
        {
            "descent_identity": True,
            "negative_curvature": True,
            "cubic_has_no_stationary_root": True,
            "quartic_has_a_downhill_minimum": True,
            "saturated_ray_has_one_target": True,
        }
    )
)
