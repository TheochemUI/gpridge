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
    assert (
        max(sum(values[i + j] ** 2 for j in range(3)) for i in range(0, len(values), 3))
        == atom_force**2
    )
assert atom_force < tolerance
assert sp.simplify(37 * atom_force**2 - 4 * tolerance**2) > 0

# A small force does not establish a local index-one root basin. With two
# unstable modes, every positive step along the dimer force can increase
# the squared force, even arbitrarily close to a stationary point.
epsilon, step = sp.symbols("epsilon step", positive=True)
hessian = sp.diag(-2, -1, 3)
gradient = sp.Matrix([epsilon, 2 * epsilon, 0])
dimer_step = sp.Matrix([epsilon, -2 * epsilon, 0])
trial_gradient = gradient + step * hessian * dimer_step
residual_change = sp.factor(trial_gradient.dot(trial_gradient) - gradient.dot(gradient))
assert sp.simplify(residual_change - 4 * epsilon**2 * step * (1 + 2 * step)) == 0
assert residual_change > 0
assert (
    sp.simplify(gradient.dot(gradient).subs(epsilon, tolerance / 4) - tolerance**2) < 0
)

print(
    json.dumps(
        {
            "status": "proved",
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "sympy_version": sp.__version__,
            "reflection_norm_defect": "4 * (g dot v)^2 * (v dot v - 1)",
            "replicated_atom_force": "3/4 * tolerance",
            "grignard_dimension_counterexample": "L2^2 = 333/16 * tolerance^2 > 4 * tolerance^2",
            "higher_index_backtracking_counterexample": str(residual_change),
            "scope": "Norm identities and stopping-policy counterexamples; no claim of search convergence.",
        },
        indent=2,
    )
)
