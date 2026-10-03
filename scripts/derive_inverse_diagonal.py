"""Verify the triangular-inverse formula used by posterior calibration."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as sp

a, b, c = sp.symbols("a b c", positive=True)
d, e, f = sp.symbols("d e f", real=True)
lower = sp.Matrix([[a, 0, 0], [d, b, 0], [e, f, c]])
inverse_lower = lower.inv()
covariance = lower * lower.T
expected = covariance.inv()
diagonal = sp.Matrix(
    [
        sum(inverse_lower[row, column] ** 2 for row in range(column, 3))
        for column in range(3)
    ]
)
assert sp.simplify(inverse_lower.T * inverse_lower - expected) == sp.zeros(3)
assert sp.simplify(diagonal - expected.diagonal().T) == sp.zeros(3, 1)
assert sp.simplify(lower * inverse_lower - sp.eye(3)) == sp.zeros(3)
print(
    json.dumps(
        {
            "dimension": 3,
            "inverse_identity": True,
            "lower_column_norm_identity": True,
            "positive_diagonal": [
                bool(sp.ask(sp.Q.positive(value))) for value in diagonal
            ],
            "oracle_calls": 0,
        },
        indent=2,
    )
)
