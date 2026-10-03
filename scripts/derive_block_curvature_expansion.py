"""Exact identities for batching independent measured curvature directions."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as sp

h = sp.symbols("h", positive=True)
diagonal = sp.symbols("d0:6", real=True)
a, b = sp.symbols("a b", nonzero=True, real=True)
identity = sp.eye(6)
hessian = sp.diag(*diagonal)
hessian[1, 4] = hessian[4, 1] = a
hessian[0, 5] = hessian[5, 0] = b
basis = identity[:, :3]
projector = identity - basis * basis.T
residuals = projector * hessian * basis[:, [1, 0]]
block = residuals * sp.diag(1 / a, 1 / b)
assert block == identity[:, [4, 5]]
expanded = basis.row_join(block)
assert expanded.T * expanded == sp.eye(5)
assert basis.T * block == sp.zeros(3, 2)

# Each force pair supplies its own column independently of the other pairs.
center = sp.Matrix(sp.symbols("x0:6", real=True))
action = sp.zeros(6, block.cols)
for column in range(block.cols):
    direction = block[:, column]
    plus = hessian * (center + h * direction)
    minus = hessian * (center - h * direction)
    action[:, column] = sp.simplify((plus - minus) / (2 * h))
assert action == hessian * block

weights = sp.Matrix(sp.symbols("w0:5", real=True))
compression = expanded.T * hessian * expanded
assert sp.expand((weights.T * compression * weights)[0]) == sp.expand(
    ((expanded * weights).T * hessian * (expanded * weights))[0]
)
complete = expanded.row_join(identity[:, 3])
assert complete.T * complete == identity
assert sp.expand((complete.T * hessian * complete).det() - hessian.det()) == 0

print(
    json.dumps(
        {
            "orthonormal_block": True,
            "independent_centered_columns": True,
            "quadratic_form_preserved": True,
            "complete_space_congruence": True,
            "scope": "Exact quadratic surface; numerical sign and complete-space checks remain required.",
            "oracle_calls": 0,
        }
    )
)
