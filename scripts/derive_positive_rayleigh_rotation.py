"""A positive directional curvature does not rule out a negative eigenmode."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json
import sympy as sp

p, q = sp.symbols("p q", positive=True)
b = sp.symbols("b", real=True)
h = sp.Matrix([[p, b], [b, q]])
v = sp.Matrix([1, 0])
assert (v.T * h * v)[0] == p
assert h * v - p * v == sp.Matrix([0, b])
assert h.det() == p * q - b**2
# For b**2 > p*q the eigenvalues have opposite signs, despite p > 0.
witness = h.subs({p: sp.Rational(1, 5), q: 2, b: sp.Rational(4, 5)})
minimum = (sp.Integer(11) - sp.sqrt(145)) / 10
assert witness.det() == -sp.Rational(6, 25)
assert sp.simplify((witness - minimum * sp.eye(2)).det()) == 0
assert minimum < 0
angle = sp.symbols("angle", real=True)
direction = sp.Matrix([sp.cos(angle), -sp.sin(angle)])
rayleigh = (direction.T * witness * direction)[0]
assert sp.diff(rayleigh, angle).subs(angle, 0) == -sp.Rational(8, 5)
print(
    json.dumps(
        {
            "sympy_version": sp.__version__,
            "initial_rayleigh": "1/5",
            "initial_downhill_rotation_derivative": "-8/5",
            "minimum_eigenvalue": str(minimum),
            "determinant": "-6/25",
            "conclusion": "A nonstationary positive Rayleigh value still admits measured descent toward a negative eigenmode.",
        },
        indent=2,
    )
)
