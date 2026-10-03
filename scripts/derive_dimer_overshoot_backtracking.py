"""Exact residual decrease after shortening an overshooting dimer step."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as sp

x = sp.symbols("x", positive=True)
curvature = sp.Integer(-400)
energy = curvature * x**2 / 2
gradient = sp.diff(energy, x)
# Reflection along the only unstable mode changes -gradient into gradient.
translated_force = gradient
proposal = x + sp.Rational(1, 100) * translated_force
assert proposal == -3 * x
residual_squared = gradient**2
assert residual_squared.subs(x, proposal) == 9 * residual_squared
half = x + (proposal - x) / 2
quarter = x + (proposal - x) / 4
assert residual_squared.subs(x, half) == residual_squared
assert quarter == 0
assert residual_squared.subs(x, quarter) == 0
print(
    json.dumps(
        {
            "status": "proved",
            "curvature": -400,
            "initial_inverse_scale": "1/100",
            "full_step_residual_ratio": 3,
            "accepted_step_fraction": "1/4",
            "scope": "Exact quadratic dimer model; a trusted overshoot does not imply a model contradiction.",
        }
    )
)
