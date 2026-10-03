"""A conservative local model matching a measured energy and gradient."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as s

x, y, rx, ry, energy, gx, gy = s.symbols("x y rx ry energy gx gy", real=True)
a, b, c, offset = s.symbols("a b c offset", real=True)
coordinates = s.Matrix([x, y])
reference = s.Matrix([rx, ry])
measured_gradient = s.Matrix([gx, gy])
potential = a * x**4 + b * x * y + c * y**2 + offset
gradient = s.Matrix([s.diff(potential, q) for q in coordinates])
at_reference = {x: rx, y: ry}
model = (
    energy
    + potential
    - potential.subs(at_reference)
    + (measured_gradient - gradient.subs(at_reference)).dot(coordinates - reference)
)
model_gradient = s.Matrix([s.diff(model, q) for q in coordinates])
assert s.simplify(model.subs(at_reference) - energy) == 0
assert s.simplify(model_gradient.subs(at_reference) - measured_gradient) == s.zeros(
    2, 1
)
assert s.simplify(
    model_gradient - (measured_gradient + gradient - gradient.subs(at_reference))
) == s.zeros(2, 1)
assert s.simplify(
    s.hessian(model, coordinates) - s.hessian(potential, coordinates)
) == s.zeros(2)
assert s.diff(model, offset) == 0

# The model error is a difference of correlated gradient errors. An affine
# random offset in the potential cancels from both anchored observations.
v0, v1, cross = s.symbols("v0 v1 cross", real=True)
covariance = s.Matrix([[v0, cross], [cross, v1]])
difference = s.Matrix([[-1, 1]])
change_variance = (difference * covariance * difference.T)[0]
assert s.expand(change_variance) == v0 + v1 - 2 * cross
assert change_variance.subs({v1: v0, cross: v0}) == 0
l00, l10, l11 = s.symbols("l00 l10 l11", real=True)
factor = s.Matrix([[l00, 0], [l10, l11]])
assert (
    s.expand(
        (difference * factor * factor.T * difference.T)[0] - ((l10 - l00) ** 2 + l11**2)
    )
    == 0
)
h = s.symbols("h", real=True)
force_covariance = (1 - h**2) * s.exp(-(h**2) / 2)
assert s.series(2 * (1 - force_covariance), h, 0, 4).removeO() == 3 * h**2
print(
    json.dumps(
        {
            "measured_energy": True,
            "measured_gradient": True,
            "conservative_gradient": True,
            "unchanged_hessian": True,
            "energy_offset_invariance": True,
            "correlated_gradient_variance": True,
            "zero_displacement_variance": True,
            "squared_exponential_local_variance": "3*h**2 + O(h**4)",
        }
    )
)
