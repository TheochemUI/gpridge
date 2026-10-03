"""Verify the joint-covariance contraction for a centered curvature stencil."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import hashlib
import json
from pathlib import Path

import sympy as sp

h = sp.symbols("h", positive=True)
u = sp.Matrix(sp.symbols("u0:2", real=True))
# Channel order is [E_plus, E_minus, g0_plus, g0_minus, g1_plus, g1_minus].
w = sp.Matrix([0, 0, u[0], -u[0], u[1], -u[1]]) / (2 * h)
c = sp.Matrix(6, 6, lambda i, j: sp.Symbol(f"c{min(i, j)}_{max(i, j)}", real=True))
expected = sum(
    u[i]
    * u[j]
    * (
        c[2 + 2 * i, 2 + 2 * j]
        + c[3 + 2 * i, 3 + 2 * j]
        - c[2 + 2 * i, 3 + 2 * j]
        - c[3 + 2 * i, 2 + 2 * j]
    )
    for i in range(2)
    for j in range(2)
) / (4 * h**2)
assert sp.expand((w.T * c * w)[0] - expected) == 0
# A rank-one PSD covariance disproves the independent-variance upper bound.
v = sp.Matrix([0, 0, 1, -1, 1, -1])
covariance = v * v.T
direction = {u[0]: 1 / sp.sqrt(2), u[1]: 1 / sp.sqrt(2)}
joint = sp.simplify((w.T * covariance * w)[0].subs(direction))
diagonal = sp.simplify(
    sum(w[i] ** 2 * covariance[i, i] for i in range(6)).subs(direction)
)
assert joint == 4 * diagonal
print(
    json.dumps(
        {
            "status": "proved",
            "sympy_version": sp.__version__,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "joint_contraction_error": "0",
            "psd_counterexample_variance_ratio": str(joint / diagonal),
            "assumptions": [
                "Symmetric positive semidefinite joint gradient covariance.",
                "Positive stencil separation and channel-major observation layout.",
            ],
        },
        indent=2,
    )
)
