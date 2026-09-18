"""Exact block identities for a complete-space saddle-index certificate."""

import json

import sympy as sp

a, c = sp.symbols("a c", positive=True)
b, x, y = sp.symbols("b x y", real=True)
positive = sp.Matrix([[a, b], [b, c]])
factor = sp.Matrix([[1, 0], [-b / c, 1]])
assert sp.simplify(factor.T * positive * factor) == sp.diag(a - b**2 / c, c)

# A negative Rayleigh direction and a positive codimension-one restriction
# force exactly one negative eigenvalue. Couplings to the negative direction
# enter its Schur complement with a nonpositive contribution.
n, p, q = sp.symbols("n p q", positive=True)
u, v = sp.symbols("u v", real=True)
hessian = sp.Matrix([[-n, u, v], [u, p, 0], [v, 0, q]])
congruence = sp.Matrix([[1, 0, 0], [-u / p, 1, 0], [-v / q, 0, 1]])
assert sp.simplify(congruence.T * hessian * congruence) == sp.diag(
    -n - u**2 / p - v**2 / q, p, q
)

# An entrywise error envelope gives a lower comparison matrix: negative
# off-diagonal magnitudes bound the quadratic form at absolute coordinates.
diagonal, error, coupling = sp.symbols("diagonal error coupling", positive=True)
worst = sp.Matrix([[diagonal - error, -coupling], [-coupling, c]])
quadratic = sp.Matrix([x, y]).dot(worst * sp.Matrix([x, y]))
completed = c * (y - coupling * x / c) ** 2 + (
    diagonal - error - coupling**2 / c
) * x**2
assert sp.expand(quadratic - completed) == 0

# Each uncertain cross term is bounded below at absolute coordinates.
# Vertices suffice because the coefficient is affine in its interval error.
edge_checks = 0
for sign_value in (-1, 1):
    for sign_error in (-1, 1):
        for sign_left in (-1, 1):
            for sign_right in (-1, 1):
                difference = sp.expand(
                    (sign_value * coupling + sign_error * error)
                    * sign_left * sign_right + coupling + error
                )
                assert difference.is_nonnegative
                edge_checks += 1
for sign_error in (-1, 1):
    assert ((sign_error + 1) * error).is_nonnegative

# Normalized Cartesian displacements recover actions of a mass-weighted
# mode by multiplying by the Cartesian mode norm and inverse square root mass.
mass = sp.diag(*sp.symbols("m1 m2 m3", positive=True))
inverse_root = mass.applyfunc(lambda value: sp.sqrt(1 / value) if value else 0)
mode = sp.Matrix(sp.symbols("v1 v2 v3", real=True))
cartesian = inverse_root * mode
cartesian_norm = sp.sqrt(cartesian.dot(cartesian))
measured_action = hessian * cartesian / cartesian_norm
assert sp.simplify(inverse_root * measured_action * cartesian_norm -
                   inverse_root * hessian * inverse_root * mode) == sp.zeros(3, 1)

print(json.dumps({
    "status": "proved",
    "sympy_version": sp.__version__,
    "congruence_errors": ["zero", "zero"],
    "comparison_quadratic_error": "zero",
    "entrywise_comparison_cases": edge_checks,
    "mass_weighted_action_error": "zero",
    "assumptions": [
        "The measured basis spans the entire physical tangent space.",
        "The Hessian is symmetric and the supplied error envelopes hold.",
        "The coarse complement is bounded below in the Loewner order.",
        "Every unresolved positive direction and its coupling to that complement is refined.",
        "Finite-difference error estimates remain empirical on a general smooth potential.",
    ],
}, indent=2))
