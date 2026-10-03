"""Exact negative-subspace witness for progressive saddle-index rejection."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as sp

a, b, x, y = sp.symbols("a b x y", positive=True)
negative = sp.diag(-a, -b)
weights = sp.Matrix([x, y])
assert (weights.T * negative * weights)[0] == -a * x**2 - b * y**2

# A positive upper Ritz value cannot certify the unmeasured complement.
hessian = sp.diag(-2, 1, -sp.Rational(1, 5), 2, 3, 4)
basis = sp.eye(6)[:, :2]
assert (basis.T * hessian * basis).eigenvals() == {-2: 1, 1: 1}
expanded = sp.eye(6)[:, :3]
ritz = expanded.T * hessian * expanded
witness = expanded[:, [0, 2]]
assert witness.T * witness == sp.eye(2)
assert witness.T * hessian * witness == sp.diag(-2, -sp.Rational(1, 5))
assert ritz.eigenvals() == {-2: 1, 1: 1, -sp.Rational(1, 5): 1}

# A measured Ritz residual exposes coupling outside the sampled subspace.
coupled = sp.diag(-2, 1, 2, 3, 4, 1)
coupled[1, 5] = coupled[5, 1] = 2
second = sp.eye(6)[:, 1]
residual = coupled * second - second
assert residual == 2 * sp.eye(6)[:, 5]
expanded = basis.row_join(residual / 2)
assert (expanded.T * coupled * expanded).eigenvals() == {-2: 1, -1: 1, 3: 1}
witness = sp.eye(6)[:, 0].row_join(second - residual / 2)
assert witness.T * coupled * witness == sp.diag(-2, -2)

print(
    json.dumps(
        {
            "status": "proved",
            "negative_witness_dimension": 2,
            "measured_dimension": 3,
            "physical_dimension": 6,
            "quadratic_form": "-a*x^2-b*y^2",
            "scope": "Exact symmetric Hessian; numerical stencils retain their resolution checks.",
        }
    )
)
