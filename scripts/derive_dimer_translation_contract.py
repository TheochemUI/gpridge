"""Check that transverse sign clipping can destroy the dimer direction."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as sp

x, y, z = sp.symbols("x y z", real=True)
coordinates = sp.Matrix([x, y, z])
energy = -(x**2) - y**2 / 2 + y**4 / 4 + 2 * z**2
gradient = sp.Matrix([sp.diff(energy, q) for q in coordinates])
hessian = sp.hessian(energy, coordinates)
point = {x: 0, y: sp.Rational(1, 4), z: 0}
axis = sp.Matrix([1, 0, 0])
force = (-gradient + 2 * axis * axis.dot(gradient)).subs(point)
assert force == sp.Matrix([0, sp.Rational(15, 64), 0])
assert hessian.subs(point) == sp.diag(-2, -sp.Rational(13, 16), 4)
clipped_force = sp.diag(1, 0, 1) * force
assert clipped_force == sp.zeros(3, 1)
assert gradient.subs(point).dot(force) == -sp.Rational(225, 4096)
assert gradient.subs({x: 0, y: 1, z: 0}) == sp.zeros(3, 1)
assert hessian.subs({x: 0, y: 1, z: 0}) == sp.diag(-2, 2, 4)
print(
    json.dumps(
        {
            "status": "proved",
            "dimer_force": ["0", "15/64", "0"],
            "clipped_force": [0, 0, 0],
            "energy_directional_derivative": "-225/4096",
            "target_spectrum": [-2, 2, 4],
            "scope": "Exact local counterexample, not a molecular convergence guarantee.",
        }
    )
)
