"""Exact block identities for a complete-space saddle-index certificate."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json
from itertools import product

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
completed = (
    c * (y - coupling * x / c) ** 2 + (diagonal - error - coupling**2 / c) * x**2
)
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
                    * sign_left
                    * sign_right
                    + coupling
                    + error
                )
                assert difference.is_nonnegative
                edge_checks += 1
for sign_error in (-1, 1):
    assert ((sign_error + 1) * error).is_nonnegative

# A positive Rayleigh interval leaves the rest of the measured block
# uncertain. Off-diagonal truncation can require a smaller stencil even
# when the softest nominal eigenvector has no directional error.
h = sp.symbols("h", positive=True)
weak_potential = x**2 / 20000 + y**2 / 200 + 160 * x * y**3
weak_gradient = sp.Matrix([sp.diff(weak_potential, axis) for axis in (x, y)])
coarse_actions = sp.Matrix.hstack(
    (weak_gradient.subs({x: h, y: 0}) - weak_gradient.subs({x: -h, y: 0})) / (2 * h),
    (weak_gradient.subs({x: 0, y: h}) - weak_gradient.subs({x: 0, y: -h})) / (2 * h),
)
fine_actions = coarse_actions.subs(h, h / 2)
weak_nominal = sp.simplify((4 * fine_actions - coarse_actions) / 3)
assert weak_nominal == sp.diag(sp.Rational(1, 10000), sp.Rational(1, 100))
truncation = sp.simplify((coarse_actions - fine_actions) / 3)
weak_errors = (truncation.applyfunc(abs) + truncation.T.applyfunc(abs)) / 2
weak_comparison = weak_nominal - weak_errors
assert weak_errors[0, 0] == 0
assert weak_comparison[0, 0] > 0
coarse_determinant = weak_comparison.det().subs(h, sp.Rational(1, 100))
fine_determinant = weak_comparison.det().subs(h, sp.Rational(1, 200))
assert coarse_determinant == -sp.Rational(3, 1000000)
assert fine_determinant == sp.Rational(3, 4000000)
assert weak_errors.subs(h, h / 2) == weak_errors / 4

# Retaining measured signs gives a second independent lower bound. For a
# symmetric perturbation D with |D_ij| <= E_ij, Cauchy-Schwarz bounds
# |v^T D v| by ||E||_F ||v||^2. A positive-semidefinite tail remainder
# cannot decrease this lower bound. Taking the larger of two valid lower
# bounds preserves each bound's useful cases.
entries = sp.Matrix(sp.symbols("e0:9", nonnegative=True)).reshape(3, 3)
vector = sp.Matrix(sp.symbols("z0:3", nonnegative=True))
outer = vector * vector.T
assert sp.expand(sum(entry**2 for entry in outer) - vector.dot(vector) ** 2) == 0

# A positive triangle of off-diagonal entries cannot attain three negative
# cross terms simultaneously. Its magnitude comparison loses that fact.
signed = sp.eye(3) / 10 + sp.ones(3) * sp.Rational(9, 10)
comparison = sp.eye(3) * sp.Rational(19, 10) - sp.ones(3) * sp.Rational(9, 10)
assert min(signed.eigenvals()) == sp.Rational(1, 10)
assert min(comparison.eigenvals()) == -sp.Rational(4, 5)
envelope = sp.ones(3) / 100
error_norm = sp.sqrt(sum(value**2 for value in envelope))
assert min(signed.eigenvals()) - error_norm == sp.Rational(7, 100)

# A rational orthogonal congruence keeps every error and tail coupling.
# Each transformed entry is affine in the original interval errors, so
# checking all vertices verifies the envelope throughout this example.
axis = sp.Matrix([1, 2, 3])
rotation = sp.eye(3) - 2 * axis * axis.T / axis.dot(axis)
assert rotation.T * rotation == sp.eye(3)
absolute_rotation = rotation.applyfunc(abs)
error_matrix = sp.Matrix([[2, 3, 5], [3, 20, 4], [5, 4, 1]]) / 1000
rotated_error = absolute_rotation.T * error_matrix * absolute_rotation
upper = [(i, j) for i in range(3) for j in range(i, 3)]
rotation_vertices = 0
for signs in product((-1, 1), repeat=6):
    perturbation = sp.zeros(3)
    for (i, j), sign in zip(upper, signs):
        perturbation[i, j] = perturbation[j, i] = sign * error_matrix[i, j]
    transformed_error = rotation.T * perturbation * rotation
    assert all(
        abs(transformed_error[i, j]) <= rotated_error[i, j]
        for i in range(3)
        for j in range(3)
    )
    rotation_vertices += 1
tail_envelope = sp.Matrix([[1, 2, 4]]) / 200
for signs in product((-1, 1), repeat=3):
    tail_action = sp.Matrix([[signs[i] * tail_envelope[i] for i in range(3)]])
    assert all(
        abs((tail_action * rotation)[i]) <= (tail_envelope * absolute_rotation)[i]
        for i in range(3)
    )
    rotation_vertices += 1

# Normalized Cartesian displacements recover actions of a mass-weighted
# mode by multiplying by the Cartesian mode norm and inverse square root mass.
mass = sp.diag(*sp.symbols("m1 m2 m3", positive=True))
inverse_root = mass.applyfunc(lambda value: sp.sqrt(1 / value) if value else 0)
mode = sp.Matrix(sp.symbols("v1 v2 v3", real=True))
cartesian = inverse_root * mode
cartesian_norm = sp.sqrt(cartesian.dot(cartesian))
measured_action = hessian * cartesian / cartesian_norm
assert sp.simplify(
    inverse_root * measured_action * cartesian_norm
    - inverse_root * hessian * inverse_root * mode
) == sp.zeros(3, 1)

print(
    json.dumps(
        {
            "status": "proved",
            "sympy_version": sp.__version__,
            "congruence_errors": ["zero", "zero"],
            "comparison_quadratic_error": "zero",
            "entrywise_comparison_cases": edge_checks,
            "off_diagonal_coarse_determinant": str(coarse_determinant),
            "off_diagonal_half_step_determinant": str(fine_determinant),
            "signed_positive_triangle_minimum": "1/10",
            "magnitude_comparison_minimum": "-4/5",
            "signed_bound_with_entrywise_error_1_over_100": "7/100",
            "outer_product_norm_identity_error": "zero",
            "rotated_error_and_tail_vertices": rotation_vertices,
            "mass_weighted_action_error": "zero",
            "assumptions": [
                "The measured basis spans the entire physical tangent space.",
                "The Hessian is symmetric and the supplied error envelopes hold.",
                "The coarse complement is bounded below in the Loewner order.",
                "Every unresolved positive direction and its coupling to that complement is refined.",
                "Finite-difference error estimates remain empirical on a general smooth potential.",
            ],
        },
        indent=2,
    )
)
