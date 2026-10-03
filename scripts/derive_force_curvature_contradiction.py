"""Pointwise force agreement does not imply curvature-sign agreement."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import hashlib
import json
from pathlib import Path

import sympy as sp

x = sp.Symbol("x", real=True)
curvature, tolerance = sp.symbols("curvature tolerance", positive=True)
true_energy = curvature * x**2 / 2
model_energy = -true_energy
true_gradient = sp.diff(true_energy, x)
model_gradient = sp.diff(model_energy, x)
separation = tolerance / (4 * curvature)
errors = [
    sp.simplify(abs((true_gradient - model_gradient).subs(x, sign * separation)))
    for sign in (-1, 1)
]
assert errors == [tolerance / 2, tolerance / 2]


def central_curvature(gradient):
    return sp.simplify(
        (gradient.subs(x, separation) - gradient.subs(x, -separation))
        / (2 * separation)
    )


assert central_curvature(true_gradient) == curvature
assert central_curvature(model_gradient) == -curvature
print(
    json.dumps(
        {
            "status": "proved",
            "sympy_version": sp.__version__,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "separation": str(separation),
            "force_errors": [str(error) for error in errors],
            "true_curvature": str(curvature),
            "model_curvature": str(-curvature),
            "scope": "Pointwise force consistency cannot veto a measured curvature contradiction.",
        },
        indent=2,
    )
)
