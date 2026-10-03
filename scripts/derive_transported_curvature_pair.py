"""Exact witnesses for ordered mode transport and anisotropic Ritz errors."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as sp

physical = sp.eye(3)[:, :2]
directions = sp.Matrix([[sp.Rational(3, 5), 0], [0, 1], [sp.Rational(4, 5), 0]])
projected = physical * physical.T * directions
assert projected[:, 1].norm() > projected[:, 0].norm()
ordered, triangular = projected.QRdecomposition()
assert ordered * triangular == projected
assert ordered[:, 0] == physical[:, 0]
permutation = sp.Matrix([[0, 1], [1, 0]])
pivoted, _ = (projected * permutation).QRdecomposition()
assert pivoted[:, 0].dot(ordered[:, 0]) == 0
assert pivoted * pivoted.T == ordered * ordered.T

h, s = sp.symbols("h s", positive=True)
c, b, d = sp.symbols("c b d", real=True)
gradient = c * s + b * s**2 + d * s**3


def central(step):
    return sp.expand((gradient.subs(s, step) - gradient.subs(s, -step)) / (2 * step))


assert sp.expand((4 * central(h / 2) - central(h)) / 3) == c
assert sp.expand((central(h) - central(h / 2)) / 3) == d * h**2 / 4

# The stiff direction's truncation cannot be assigned to the weak Ritz value.
exact = sp.diag(-14, -sp.Rational(1, 1000))
errors = sp.diag(sp.Rational(3, 1000), sp.Rational(1, 1000000))
assert max(exact.eigenvals()) + errors[0, 0] > 0
for ordering in (sp.eye(2), permutation):
    upper = ordering.T * (exact + errors) * ordering
    assert max(upper.eigenvals()) == -sp.Rational(999, 1000000)

print(
    json.dumps(
        {
            "sympy_version": sp.__version__,
            "ordered_transport_first_direction_preserved": True,
            "pivoted_transport_first_direction_overlap": 0,
            "projected_subspaces_equal": True,
            "richardson_curvature_error": "0",
            "coarse_truncation_at_half_step": "d*h**2/4",
            "negative_pair_upper_bound_in_both_orders": "-999/1000000",
            "assumptions": [
                "The physical basis is orthonormal and projected directions are independent.",
                "The supplied componentwise errors bound the symmetric restriction.",
                "Richardson truncation remains an empirical estimate on a general potential.",
            ],
        },
        indent=2,
    )
)
