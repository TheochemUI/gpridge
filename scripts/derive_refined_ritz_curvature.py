"""Exact polynomial witness for refining an unresolved negative Ritz pair."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import hashlib
import json
from pathlib import Path

import sympy as sp

q = sp.Matrix(sp.symbols("q0:3", real=True))
v = sp.Matrix(sp.symbols("v0:3", real=True))
h = sp.symbols("h", positive=True)
b = sp.symbols("b", real=True)
energy = -(q[0] ** 2) + q[1] ** 2 / 2 - q[2] ** 2 / 200 + b * q[1] ** 3 * q[2]
gradient = sp.Matrix([sp.diff(energy, coordinate) for coordinate in q])
hessian = sp.hessian(energy, q).subs(dict.fromkeys(q, 0))
assert hessian == sp.diag(-2, 1, -sp.Rational(1, 100))


def action(direction, step):
    plus = gradient.subs(dict(zip(q, step * direction)))
    minus = gradient.subs(dict(zip(q, -step * direction)))
    return sp.simplify((plus - minus) / (2 * step))


refined = sp.simplify((4 * action(v, h / 2) - action(v, h)) / 3)
assert sp.simplify(refined - hessian * v) == sp.zeros(3, 1)
measured = sp.Matrix.hstack(*(action(sp.eye(3)[:, i], h) for i in range(3)))
measured = measured.subs(b, sp.Rational(1, 20) / h**2)
skew = (measured - measured.T) / 2
resolution_squared = sp.trace(skew.T * skew)
assert resolution_squared == sp.Rational(1, 800)
assert resolution_squared > hessian[2, 2] ** 2

# A negative-definite compression witnesses at least two negative directions.
# The fine stencil cancels the quartic energy's directional truncation for
# every vector, including vectors rotated away from the Cartesian axes.
basis = sp.Matrix([[1, 0], [0, -sp.Rational(1, 40)], [0, 1]])
ritz = basis.T * hessian * basis
assert ritz[0, 0] < 0 and ritz.det() > 0
# Extra positive directions do not affect the negative subspace witness.
extended_hessian = sp.diag(hessian, 2, 3, 4)
extended_basis = basis.col_join(sp.zeros(3, 2))
assert extended_basis.T * extended_hessian * extended_basis == ritz
print(
    json.dumps(
        {
            "status": "proved",
            "sympy_version": sp.__version__,
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "full_stencil_resolution_squared": str(resolution_squared),
            "refined_action_error": "zero for every direction",
            "ritz_inertia": {"negative": 2, "positive": 0, "zero": 0},
            "assumptions": [
                "Exact arithmetic and the stated quartic energy.",
                "General smooth potentials require a numerical truncation assessment.",
                "Two negative Ritz values reject index one; two measured directions cannot certify index one.",
            ],
        },
        indent=2,
    )
)
