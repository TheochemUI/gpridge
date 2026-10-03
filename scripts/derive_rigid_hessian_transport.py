"""Verify rigid Hessian actions and linear completion without stationarity."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as sp

x, y, z, length = sp.symbols("x y z length", real=True)
r = sp.Matrix([x, y, z])
energy = (r.dot(r) - length**2) ** 2 / 4
gradient = sp.Matrix([sp.diff(energy, q) for q in r])
hessian = sp.hessian(energy, r)
for axis in sp.eye(3).columnspace():
    assert sp.simplify(hessian * axis.cross(r) - axis.cross(gradient)) == sp.zeros(3, 1)

pair_hessian = hessian.row_join(-hessian).col_join((-hessian).row_join(hessian))
for axis in sp.eye(3).columnspace():
    translation = axis.col_join(axis)
    assert sp.simplify(pair_hessian * translation) == sp.zeros(6, 1)

# Completing a measured subspace with its rigid directions is a change of
# basis. Every known action participates in the reconstructed action.
a, b, c, d = sp.symbols("a b c d")
u, v, w, t = sp.symbols("u v w t")
operator = sp.Matrix([[a, b], [c, d]])
basis = sp.Matrix([[u, v], [w, t]])
assert sp.simplify((operator * basis) * basis.inv() - operator) == sp.zeros(2, 2)
print(
    json.dumps(
        {
            "status": "proved",
            "sympy_version": sp.__version__,
            "identities": [
                "H translation = 0",
                "H (omega cross R) = omega cross gradient",
                "(H B) inverse(B) = H",
            ],
            "scope": "Invariant polynomial and exact basis identities; floating-point transport is tested separately.",
        },
        indent=2,
    )
)
