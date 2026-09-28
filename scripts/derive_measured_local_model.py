"""A conservative local model matching a measured energy and gradient."""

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
    + potential - potential.subs(at_reference)
    + (measured_gradient - gradient.subs(at_reference)).dot(coordinates - reference)
)
model_gradient = s.Matrix([s.diff(model, q) for q in coordinates])
assert s.simplify(model.subs(at_reference) - energy) == 0
assert s.simplify(model_gradient.subs(at_reference) - measured_gradient) == s.zeros(2, 1)
assert s.simplify(model_gradient - (measured_gradient + gradient - gradient.subs(at_reference))) == s.zeros(2, 1)
assert s.simplify(s.hessian(model, coordinates) - s.hessian(potential, coordinates)) == s.zeros(2)
assert s.diff(model, offset) == 0
print(json.dumps({"measured_energy": True, "measured_gradient": True,
                  "conservative_gradient": True, "unchanged_hessian": True,
                  "energy_offset_invariance": True}))
