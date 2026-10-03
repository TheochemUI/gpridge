"""Exact symmetric completion of measured Hessian columns over a prior."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as sp


def symmetric(name, n):
    out = sp.zeros(n)
    for i in range(n):
        for j in range(i, n):
            out[i, j] = out[j, i] = sp.Symbol(f"{name}{i}{j}", real=True)
    return out


def frobenius_squared(matrix):
    return sp.expand(sum(value**2 for value in matrix))


n, k = 4, 2
prior = symmetric("a", n)
basis = sp.eye(n)[:, :k]
measured_block = symmetric("s", k)
cross = sp.Matrix(2, 2, lambda i, j: sp.Symbol(f"y{i}{j}", real=True))
action = measured_block.col_join(cross)


def complete(a, v, y):
    residual = y - a * v
    measured_residual = v.T * residual
    return sp.expand(
        a
        + residual * v.T
        + v * residual.T
        - v * (measured_residual + measured_residual.T) * v.T / 2
    )


completed = complete(prior, basis, action)
assert completed == completed.T
assert completed * basis == action
assert completed[k:, k:] == prior[k:, k:]

# All admissible symmetric matrices differ only in the unmeasured block.
free = symmetric("z", n - k)
perturbation = sp.zeros(n)
perturbation[k:, k:] = free
excess = frobenius_squared(completed + perturbation - prior)
excess -= frobenius_squared(completed - prior)
assert sp.expand(excess - frobenius_squared(free)) == 0

# Finite-difference asymmetry is symmetrized, never assigned to the prior.
t = sp.Symbol("t", real=True)
skew = sp.Matrix([[0, t], [-t, 0]])
inconsistent = action + basis * skew
assert complete(prior, basis, inconsistent) == completed

# A change of orthonormal coordinates changes neither the completion nor
# the Frobenius distance. This also covers a physical Cartesian restriction.
rotation = sp.eye(n)
rotation[1:3, 1:3] = sp.Matrix(
    [[sp.Rational(3, 5), -sp.Rational(4, 5)], [sp.Rational(4, 5), sp.Rational(3, 5)]]
)
assert rotation.T * rotation == sp.eye(n)
assert sp.simplify(
    complete(rotation * prior * rotation.T, rotation * basis, rotation * action)
    - rotation * completed * rotation.T
) == sp.zeros(n)

# A measured coupling hides a second negative direction from the initial
# Ritz block. The completion uses the accurate unmeasured prior block.
witness = sp.diag(-4, 1, 10, 1)
witness[1, 2] = witness[2, 1] = 2
witness[1, 3] = witness[3, 1] = 1
witness_prior = sp.diag(-4, 1, 10, 1)
assert complete(witness_prior, basis, witness * basis) == witness
assert sorted(witness[:2, :2].eigenvals()) == [-4, 1]
assert witness[1:, 1:].det() == -4

# A positive absolute-spectrum preconditioner acts only in the unmeasured
# space. Its correction preserves a nonzero residual's descent pairing.
d1, d2 = sp.symbols("d1 d2", positive=True)
r1, r2 = sp.symbols("r1 r2", real=True)
unmeasured = rotation[:, k:]
inverse = unmeasured * sp.diag(1 / d1, 1 / d2) * unmeasured.T
residual = unmeasured * sp.Matrix([r1, r2])
assert sp.simplify((rotation[:, :k].T * inverse)) == sp.zeros(k, n)
assert sp.simplify((residual.T * inverse * residual)[0] - r1**2 / d1 - r2**2 / d2) == 0

print(
    json.dumps(
        {
            "sympy_version": sp.__version__,
            "symmetric": True,
            "compatible_measured_columns_exact": True,
            "unmeasured_prior_block_preserved": True,
            "frobenius_objective_excess": str(frobenius_squared(free)),
            "antisymmetric_measured_block_removed": True,
            "orthogonal_equivariance": True,
            "witness_positive_initial_ritz_value": 1,
            "witness_transverse_determinant": -4,
            "projected_preconditioner_residual_pairing": "r1**2/d1 + r2**2/d2",
            "assumptions": [
                "The prior is symmetric and the measured basis is orthonormal.",
                "Exact column interpolation requires a symmetric measured block.",
                "The completion orders probes; it supplies no measured index certificate.",
            ],
        },
        indent=2,
    )
)
