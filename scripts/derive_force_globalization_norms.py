"""Exact norm distinctions used by molecular dimer globalization."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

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

# A preconditioned proposal can mix a negative mode with a stable one.
# Its span with the dimer axis then misses the second negative direction,
# although the force residual increases for every positive step.
mixed_gradient = sp.Matrix([epsilon, 4 * epsilon, epsilon])
mixed_step = sp.Matrix([epsilon, -4 * epsilon, -3 * epsilon])
mixed_trial = mixed_gradient + step * hessian * mixed_step
mixed_change = sp.factor(
    mixed_trial.dot(mixed_trial) - mixed_gradient.dot(mixed_gradient)
)
assert sp.simplify(mixed_change - epsilon**2 * step * (10 + 101 * step)) == 0
assert mixed_change > 0
transverse = sp.Matrix([0, -4, -3])
assert (
    transverse.dot(hessian * transverse) / transverse.dot(transverse)
) == sp.Rational(11, 25)
assert mixed_gradient.dot(mixed_step) < 0

# The local saddle merit reverses the selected mode's gradient and
# curvature while retaining transverse energy descent. Its line search
# distinguishes a transverse escape from a stable-direction overshoot.
coordinates = sp.Matrix(sp.symbols("s0:3", real=True))
components = sp.Matrix(sp.symbols("p0:3", real=True))
eigenvalues = sp.symbols("lambda0:3", real=True)
quadratic = components.dot(coordinates) + (
    coordinates.dot(sp.diag(*eigenvalues) * coordinates) / 2
)
merit = (
    quadratic
    - 2 * components[0] * coordinates[0]
    - eigenvalues[0] * coordinates[0] ** 2
)
assert sp.hessian(merit, coordinates) == sp.diag(
    -eigenvalues[0], eigenvalues[1], eigenvalues[2]
)
assert (
    sp.Matrix([sp.diff(merit, x) for x in coordinates]).subs(
        dict.fromkeys(coordinates, 0)
    )
    == sp.diag(-1, 1, 1) * components
)
escape_merit = epsilon**2 * (-20 * step + sp.Rational(13, 2) * step**2)
escape_change = (
    mixed_gradient.dot(step * mixed_step)
    + (step * mixed_step).dot(hessian * (step * mixed_step)) / 2
    - 2 * mixed_gradient[0] * step * mixed_step[0]
    - hessian[0, 0] * (step * mixed_step[0]) ** 2
)
assert sp.simplify(escape_change - escape_merit) == 0
assert escape_merit.subs(step, 1) < -5 * epsilon**2
overshoot_merit = epsilon**2 * (-sp.Rational(173, 10) * step + 128 * step**2)
overshoot_gradient = sp.Matrix([epsilon, 4 * epsilon, epsilon / 10])
overshoot_hessian = sp.diag(-2, -1, 30)
overshoot_change = (
    overshoot_gradient.dot(step * mixed_step)
    + (step * mixed_step).dot(overshoot_hessian * (step * mixed_step)) / 2
    - 2 * overshoot_gradient[0] * step * mixed_step[0]
    - overshoot_hessian[0, 0] * (step * mixed_step[0]) ** 2
)
assert sp.simplify(overshoot_change - overshoot_merit) == 0
armijo = -sp.Rational(173, 40) * epsilon**2 * step
for alpha in (1, sp.Rational(1, 2), sp.Rational(1, 4), sp.Rational(1, 8)):
    assert sp.simplify((overshoot_merit - armijo).subs(step, alpha)) > 0
assert sp.simplify((overshoot_merit - armijo).subs(step, sp.Rational(1, 16))) < 0

# A positive inverse approximation preserves merit descent but does not
# preserve descent of the squared force. A reflected-gradient restart
# restores residual descent on an index-one quadratic.
local_hessian = sp.diag(-1, 100, 1)
local_gradient = epsilon * sp.Matrix([-10, -1, 0])
reflection = sp.diag(-1, 1, 1)
inverse_approximation = sp.Matrix(
    [[1, sp.Rational(9, 10), 0], [sp.Rational(9, 10), 1, 0], [0, 0, 1]]
)
assert inverse_approximation.is_positive_definite
preconditioned = -inverse_approximation * reflection * local_gradient
restarted = -reflection * local_gradient
assert (
    sp.simplify(local_gradient.dot(local_hessian * preconditioned)) == 709 * epsilon**2
)
assert (
    sp.simplify((reflection * local_gradient).dot(preconditioned)) == -83 * epsilon**2
)
assert sp.simplify(local_gradient.dot(local_hessian * restarted)) == -200 * epsilon**2

# On an index-one quadratic, curvature scaling solves the linear root
# equation. A nonnegative trust-region shift preserves residual descent.
a, b, c = sp.symbols("a b c", positive=True)
shift = sp.symbols("shift", nonnegative=True)
g0, g1, g2 = sp.symbols("g0 g1 g2", real=True)
spectral_hessian = sp.diag(-a, b, c)
gradient = sp.Matrix([g0, g1, g2])
scaled_step = sp.Matrix([g0 / (a + shift), -g1 / (b + shift), -g2 / (c + shift)])
scaled_slope = gradient.dot(spectral_hessian * scaled_step)
assert sp.simplify(scaled_slope) == -a * g0**2 / (a + shift) - b * g1**2 / (
    b + shift
) - c * g2**2 / (c + shift)
assert sp.simplify(scaled_slope.subs(shift, 0) + gradient.dot(gradient)) == 0
assert sp.simplify(
    gradient + spectral_hessian * scaled_step.subs(shift, 0)
) == sp.zeros(3, 1)

signed_values = sp.symbols("l0 l1 l2", real=True)
normal_shift = sp.symbols("normal_shift", positive=True)
residual_step = sp.Matrix(
    [
        -value * component / (value**2 + normal_shift)
        for value, component in zip(signed_values, gradient)
    ]
)
residual_slope = gradient.dot(sp.diag(*signed_values) * residual_step)
assert (
    sp.simplify(
        residual_slope
        + sum(
            value**2 * component**2 / (value**2 + normal_shift)
            for value, component in zip(signed_values, gradient)
        )
    )
    == 0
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
            "mixed_direction_counterexample": str(mixed_change),
            "local_saddle_merit_overshoot": str(overshoot_merit),
            "local_saddle_merit_accepted_scale": "1/16",
            "positive_preconditioner_residual_slope": "709 * epsilon^2",
            "reflected_gradient_restart_residual_slope": "-200 * epsilon^2",
            "curvature_scaled_residual_slope": str(scaled_slope),
            "regularized_force_root_residual_slope": str(residual_slope),
            "scope": "Norm identities and stopping-policy counterexamples; no claim of search convergence.",
        },
        indent=2,
    )
)
