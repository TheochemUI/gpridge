"""Exact norm distinctions used by molecular dimer globalization."""

import hashlib
import json
from pathlib import Path

import sympy as sp

g = sp.Matrix(sp.symbols("g0:6", real=True))
v = sp.Matrix(sp.symbols("v0:6", real=True))
reflected = g - 2 * g.dot(v) * v
defect = sp.expand(reflected.dot(reflected) - g.dot(g))
assert sp.expand(defect - 4 * g.dot(v) ** 2 * (v.dot(v) - 1)) == 0

# A normalized reflection preserves total squared force, not the maximum
# over Cartesian atom blocks. The distinction holds even for two atoms.
force = sp.Matrix([3, 0, 0, 0, 0, 0])
axis = sp.Matrix([sp.Rational(3, 5), 0, 0, sp.Rational(4, 5), 0, 0])
trial = force - 2 * force.dot(axis) * axis
assert trial.dot(trial) == force.dot(force) == 9
assert max(sum(trial[i + j] ** 2 for j in range(3)) for i in (0, 3)) < 9

# Replicating a fixed atom-force block leaves the physical maximum fixed
# while the total squared force grows linearly with the number of blocks.
tolerance = sp.symbols("tolerance", positive=True)
atom_force = sp.Rational(3, 4) * tolerance
for atoms in (1, 2, 8, 37, 100):
    values = sp.Matrix([atom_force, 0, 0] * atoms)
    assert sp.simplify(values.dot(values) - atoms * atom_force**2) == 0
    assert max(sum(values[i + j] ** 2 for j in range(3))
               for i in range(0, len(values), 3)) == atom_force**2
assert atom_force < tolerance
assert sp.simplify(37 * atom_force**2 - 4 * tolerance**2) > 0

print(json.dumps({
    "status": "proved",
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "sympy_version": sp.__version__,
    "reflection_norm_defect": "4 * (g dot v)^2 * (v dot v - 1)",
    "replicated_atom_force": "3/4 * tolerance",
    "grignard_dimension_counterexample": "L2^2 = 333/16 * tolerance^2 > 4 * tolerance^2",
    "scope": "Norm identities and stopping-policy counterexamples; no claim of search convergence.",
}, indent=2))
