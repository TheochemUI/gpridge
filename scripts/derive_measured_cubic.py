"""Identify the cubic terms supplied by central gradient stencils."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import hashlib
import json
from pathlib import Path

import sympy as sp

x, y, h = sp.symbols("x y h", real=True, nonzero=True)
a, b, c, d = sp.symbols("a b c d", real=True)
energy = (a * x**3 + 3 * b * x**2 * y + 3 * c * x * y**2 + d * y**3) / 6
gradient = sp.Matrix([sp.diff(energy, x), sp.diff(energy, y)])
mode = sp.Matrix(sp.symbols("v0:2", real=True))


def action(axis):
    plus = gradient.subs({x: h * axis[0], y: h * axis[1]}, simultaneous=True)
    minus = gradient.subs({x: -h * axis[0], y: -h * axis[1]}, simultaneous=True)
    return sp.simplify((plus + minus) / h**2)


def contraction(axes, direction):
    result = 0
    for axis in axes.columnspace():
        overlap = direction.dot(axis)
        measured = action(axis)
        result += overlap**2 * (
            3 * direction.dot(measured) - 2 * overlap * axis.dot(measured)
        )
    return sp.expand(result)


expected = sp.expand(6 * energy.subs({x: mode[0], y: mode[1]}, simultaneous=True))
rotated = sp.Matrix(
    [[sp.Rational(3, 5), -sp.Rational(4, 5)], [sp.Rational(4, 5), sp.Rational(3, 5)]]
)
for axes in (sp.eye(2), rotated, rotated * sp.diag(-1, 1)):
    assert sp.simplify(contraction(axes, mode) - expected) == 0
    assert sp.simplify(contraction(axes, -mode) + expected) == 0

# A diagonal-axis stencil does not identify a term with three distinct axes.
z, t = sp.symbols("z t", real=True)
unidentified = x * y * z
three_gradient = sp.Matrix([sp.diff(unidentified, q) for q in (x, y, z)])
for axis in sp.eye(3).columnspace():
    assert three_gradient.subs(dict(zip((x, y, z), h * axis))) == sp.zeros(3, 1)
assert sp.diff(unidentified.subs({x: t, y: t, z: t}), t, 3) == 6

f, curvature, cubic = sp.symbols("f curvature cubic", real=True)
discriminant = curvature**2 - 2 * cubic * f
assert sp.expand(discriminant.subs({f: -f, cubic: -cubic}) - discriminant) == 0

# The even gradient stencil contains the directional cubic plus an h^2
# contribution from the fifth energy derivative. Two radii remove that term.
q = sp.symbols("q", real=True)
third, fourth, fifth = sp.symbols("third fourth fifth", real=True)
line_energy = (
    f * q
    + curvature * q**2 / 2
    + third * q**3 / 6
    + fourth * q**4 / 24
    + fifth * q**5 / 120
)
line_gradient = sp.diff(line_energy, q)
coarse = (line_gradient.subs(q, h) + line_gradient.subs(q, -h) - 2 * f) / h**2
fine = (line_gradient.subs(q, h / 2) + line_gradient.subs(q, -h / 2) - 2 * f) / (
    h / 2
) ** 2
assert sp.simplify((4 * fine - coarse) / 3 - third) == 0
print(
    json.dumps(
        {
            "status": "proved",
            "sympy_version": sp.__version__,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "bivariate_contraction": str(expected),
            "checks": [
                "axis signs",
                "mode sign",
                "orthogonal basis",
                "stationary discriminant",
                "two-radius cubic extrapolation",
            ],
            "limitation": "Three-distinct-axis cubic coefficients are not identified by axis stencils.",
        },
        indent=2,
    )
)
