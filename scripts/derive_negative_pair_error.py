"""Prove the componentwise error bound for a negative two-mode compression."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as sp

p, q, r = sp.symbols("p q r", positive=True)
u, v = sp.symbols("u v", real=True)
quadratic = -p * u**2 + 2 * r * u * v - q * v**2
completed = -p * (u - r * v / p) ** 2 - (p * q - r**2) * v**2 / p
assert sp.expand(quadratic - completed) == 0
gap, coupling = sp.symbols("gap coupling", positive=True)
root = sp.sqrt(gap**2 / 4 + coupling**2)
assert sp.simplify(coupling**2 / (root + gap / 2) - (root - gap / 2)) == 0

# Replacing off-diagonal entries by their absolute upper bounds majorizes
# the quadratic form at the componentwise absolute value of each vector.
weak = sp.Rational(1, 5000)
matrix = sp.diag(-3, -weak)
errors = sp.Matrix(
    [
        [sp.Rational(1, 10000), sp.Rational(1, 1000)],
        [sp.Rational(1, 1000), sp.Rational(1, 20000)],
    ]
)
upper = matrix + errors
assert upper[0, 0] < 0 and upper.det() > 0
assert errors.norm() > weak
for first in (-1, 1):
    for second in (-1, 1):
        for off in (-1, 1):
            perturbed = matrix + sp.Matrix(
                [
                    [first * errors[0, 0], off * errors[0, 1]],
                    [off * errors[0, 1], second * errors[1, 1]],
                ]
            )
            assert perturbed[0, 0] < 0 and perturbed.det() > 0

# Diagonal signs alone do not control the inertia when coupling can change.
ambiguous = sp.diag(-3, -sp.Rational(1, 20000000))
coupled = ambiguous + sp.Matrix([[0, errors[0, 1]], [errors[0, 1], 0]])
assert coupled.det() < 0

print(
    json.dumps(
        {
            "status": "proved",
            "sympy_version": sp.__version__,
            "quadratic_completion_error": str(sp.expand(quadratic - completed)),
            "negative_pair_determinant_lower_bound": str(upper.det()),
            "ambiguous_coupling_determinant": str(coupled.det()),
            "assumptions": [
                "The Hessian compression is symmetric.",
                "Each entry error lies inside the supplied symmetric error envelope.",
                "Stencil differences are empirical errors, not bounds on all higher derivatives.",
                "A negative pair rejects index one and cannot establish index-one acceptance.",
            ],
        },
        indent=2,
    )
)
