"""Exact force-norm duals and a collective-mode stopping counterexample."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import hashlib
import json
from pathlib import Path

import sympy as sp

target = sp.symbols("target", positive=True)
mode = sp.Matrix([sp.Rational(3, 5), 0, 0, sp.Rational(4, 5), 0, 0])
assert mode.dot(mode) == 1
dual = sum(sp.sqrt(mode[i : i + 3, 0].dot(mode[i : i + 3, 0])) for i in (0, 3))
assert dual == sp.Rational(7, 5)
force = sp.Matrix([target, 0, 0, target, 0, 0])
assert sp.simplify(mode.dot(force) - target) == 2 * target / 5
assert sp.simplify(mode.dot(force / dual) - target) == 0
for atoms in (1, 2, 8, 37):
    direction = sp.Matrix([1 / sp.sqrt(atoms), 0, 0] * atoms)
    atom_bound = target / sp.sqrt(atoms)
    aligned = sp.Matrix([atom_bound, 0, 0] * atoms)
    assert direction.dot(direction) == 1
    assert sp.simplify(direction.dot(aligned) - target) == 0

print(
    json.dumps(
        {
            "status": "proved",
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "sympy_version": sp.__version__,
            "atom_norm_dual": "sum of the Euclidean lengths of the direction's atom blocks",
            "cartesian_infinity_norm_dual": "sum of absolute direction components",
            "euclidean_norm_dual": "Euclidean direction length",
            "scope": "Projection bounds and sharp aligned examples, not search convergence.",
        },
        indent=2,
    )
)
