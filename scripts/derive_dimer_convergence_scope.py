# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13,<2"]
# ///
"""Exact counterexamples delimiting dimer and surrogate error claims.

The calculations concern idealized quadratic surfaces. They do not assert
convergence of a finite-difference dimer on a changing GP surrogate.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as sp


def main():
    x, y = sp.symbols("x y", real=True)
    a, b = sp.symbols("a b", positive=True)
    position = sp.Matrix([x, y])
    hessian = sp.diag(-a, b)
    _energy = (position.T * hessian * position)[0] / 2
    gradient = hessian * position
    axis = sp.Matrix([1, 0])
    velocity = -gradient + 2 * axis * axis.dot(gradient)
    energy_rate = sp.expand(gradient.dot(velocity))
    assert energy_rate == a**2 * x**2 - b**2 * y**2
    assert energy_rate.subs({a: 1, b: 1, x: 1, y: 0}) == 1
    assert energy_rate.subs({a: 1, b: 1, x: 0, y: 1}) == -1

    # On this fixed quadratic with the exact negative mode, the force
    # residual does decay. These assumptions are part of the identity.
    residual_rate = sp.expand(gradient.dot(hessian * velocity))
    assert residual_rate == -(a**3) * x**2 - b**3 * y**2

    # A constant gradient bias along a soft positive mode moves the
    # surrogate saddle by epsilon/b, regardless of the negative mode a.
    epsilon = sp.Symbol("epsilon", positive=True)
    bias = sp.Matrix([0, epsilon])
    surrogate_stationary = hessian.inv() * bias
    assert hessian * surrogate_stationary - bias == sp.zeros(2, 1)
    assert surrogate_stationary == sp.Matrix([0, epsilon / b])
    true_distance = sp.sqrt(surrogate_stationary.dot(surrogate_stationary))
    claimed_distance = epsilon / a
    counterexample = {a: 10, b: sp.Rational(1, 10)}
    assert sp.simplify((true_distance / claimed_distance).subs(counterexample)) == 100

    print(
        json.dumps(
            {
                "status": "verified",
                "energy_directional_derivative": str(energy_rate),
                "half_squared_gradient_directional_derivative": str(residual_rate),
                "stationary_point_displacement": str(true_distance),
                "negative_mode_bound_underestimate_factor": 100,
                "scope": "Exact quadratic identities; no global dimer convergence theorem.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
