"""Exact contraction of a frozen posterior and its active residual update."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import hashlib
import json
from pathlib import Path

import sympy as sp


def matrix(name, rows, columns):
    return sp.Matrix(rows, columns, lambda i, j: sp.Symbol(f"{name}_{i}_{j}"))


prior = matrix("k", 2, 2)
cross = matrix("b", 3, 2)
inverse = matrix("s", 3, 3)
weights = matrix("w", 2, 1)
background = prior - cross.T * inverse * cross
contracted = (weights.T * prior * weights)[0] - (
    (cross * weights).T * inverse * (cross * weights)
)[0]
assert sp.expand((weights.T * background * weights)[0] - contracted) == 0

residual = matrix("r", 2, 2)
added_cross = matrix("a", 2, 2)
added_inverse = matrix("t", 2, 2)
posterior = background + residual - added_cross * added_inverse * added_cross.T
conditional = (
    contracted
    + (weights.T * residual * weights)[0]
    - ((added_cross.T * weights).T * added_inverse * (added_cross.T * weights))[0]
)
assert sp.expand((weights.T * posterior * weights)[0] - conditional) == 0

print(
    json.dumps(
        {
            "status": "proved",
            "sympy_version": sp.__version__,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "background_contraction_error": "0",
            "active_contraction_error": "0",
            "assumptions": [
                "Exact arithmetic with compatible observation-channel layouts.",
                "The inverse actions and prior covariances match the fitted model.",
                "Both operands contain latent covariance; observation noise is not added to the query.",
            ],
        },
        indent=2,
    )
)
