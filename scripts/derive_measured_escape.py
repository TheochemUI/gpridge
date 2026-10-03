"""Verify energy, curvature and force constraints on measured escapes."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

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

# Energy descent can leave the force-convergence region even after the
# transverse curvature becomes positive. Force and index need separate tests.
x, y, z = s.symbols("x y z", real=True)
surface = -(x**2) / 2 - y**2 / 20 + y**4 / 4 + z**2 / 2
gradient = s.Matrix([s.diff(surface, v) for v in (x, y, z)])
hessian = s.hessian(surface, (x, y, z))
short = {x: 0, y: s.Rational(19, 100), z: 0}
long = {x: 0, y: s.Rational(38, 100), z: 0}
threshold = s.Rational(15, 1000)
assert surface.subs(long) < surface.subs(short) < 0
assert abs(gradient[1].subs(short)) < threshold < abs(gradient[1].subs(long))
assert hessian.subs(short)[0, 0] < 0
assert hessian.subs(short)[1, 1] > 0
assert hessian.subs(short)[2, 2] > 0
assert (
    s.expand(
        (surface.subs({x: 0, y: 2 * t, z: 0}) - surface.subs({x: 0, y: t, z: 0}))
        - 3 * t**2 * (5 * t**2 - s.Rational(1, 5)) / 4
    )
    == 0
)
print(
    json.dumps(
        {
            "descent_identity": True,
            "negative_curvature": True,
            "cubic_has_no_stationary_root": True,
            "quartic_has_a_downhill_minimum": True,
            "saturated_ray_has_one_target": True,
            "lower_energy_can_violate_force_tolerance_at_index_one": True,
        }
    )
)
