"""Derive the boundary minimizer of a measured indefinite saddle model."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as s

x, y, z = s.symbols("x y z", real=True)
model = s.Rational(3, 5) * x - z + x**2 - y**2 / 2 + 2 * z**2
gap = (
    s.Rational(3, 2) * (x + s.Rational(1, 5)) ** 2
    + s.Rational(5, 2) * (z - s.Rational(1, 5)) ** 2
    + (1 - x**2 - y**2 - z**2) / 2
)
assert s.expand(model + s.Rational(33, 50) - gap) == 0
step = s.Matrix([-s.Rational(1, 5), s.sqrt(23) / 5, s.Rational(1, 5)])
mu = s.diag(2, -1, 4)
force = s.Matrix([-s.Rational(3, 5), 0, 1])
assert step.dot(step) == 1
assert (mu + s.eye(3)) * step == force
minimum = s.simplify(model.subs(dict(zip((x, y, z), step))))
assert minimum == -s.Rational(33, 50)
interior = model.subs({x: -s.Rational(1, 5), y: 0, z: s.Rational(1, 5)})
assert interior == -s.Rational(1, 5)
assert minimum < interior
print(
    json.dumps(
        {
            "shifted_stationarity": True,
            "boundary_norm": True,
            "global_gap_identity": True,
            "model_improvement": str(minimum - interior),
        }
    )
)
