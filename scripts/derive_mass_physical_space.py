"""Exact finite-force index comparison for Cartesian rigid-motion gauges."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import itertools
import json
import sympy as sp

positions = [sp.Matrix(point) for point in [(0, 0, 0), (4, 0, 0), (0, 3, 0)]]
rigid = sp.zeros(9, 6)
for atom, position in enumerate(positions):
    rigid[3 * atom : 3 * atom + 3, :3] = sp.eye(3)
    for axis in range(3):
        rigid[3 * atom : 3 * atom + 3, 3 + axis] = sp.eye(3)[:, axis].cross(position)
mass = sp.diag(1, 1, 1, 12, 12, 12, 16, 16, 16)
unit = sp.Matrix.hstack(*rigid.T.nullspace())
weighted = sp.Matrix.hstack(*(rigid.T * mass).nullspace())
assert rigid.T * unit == sp.zeros(6, 3)
assert rigid.T * mass * weighted == sp.zeros(6, 3)


def inertia(matrix):
    minors = [sp.S.One] + [matrix[:i, :i].det() for i in range(1, 4)]
    if any(value == 0 for value in minors):
        return None
    pivots = [sp.factor(minors[i + 1] / minors[i]) for i in range(3)]
    return sum(int(bool(value < 0)) for value in pivots), pivots


for extensions in itertools.product(
    [sp.Rational(n, 1000) for n in (-20, -5, 0, 5, 20)], repeat=3
):
    hessian = sp.zeros(9)
    gradient = sp.zeros(9, 1)
    stiffnesses = [-sp.S.One, sp.Rational(1, 1000), sp.S.One]
    for (left, right), stiffness, extension in zip(
        [(0, 1), (0, 2), (1, 2)], stiffnesses, extensions
    ):
        delta = positions[left] - positions[right]
        distance = sp.sqrt(delta.dot(delta))
        direction = delta / distance
        block = stiffness * (
            direction * direction.T
            + extension / distance * (sp.eye(3) - direction * direction.T)
        )
        for row, sign_row in ((left, 1), (right, -1)):
            gradient[3 * row : 3 * row + 3, 0] += (
                sign_row * stiffness * extension * direction
            )
            for col, sign_col in ((left, 1), (right, -1)):
                hessian[3 * row : 3 * row + 3, 3 * col : 3 * col + 3] += (
                    sign_row * sign_col * block
                )
    first = inertia(unit.T * hessian * unit)
    second = inertia(weighted.T * hessian * weighted)
    if first is not None and second is not None and first[0] == 1 and second[0] == 2:
        print(
            json.dumps(
                {
                    "extensions": list(map(str, extensions)),
                    "stiffnesses": list(map(str, stiffnesses)),
                    "unit_inertia": first[0],
                    "mass_inertia": second[0],
                    "unit_ldl_pivots": list(map(str, first[1])),
                    "mass_ldl_pivots": list(map(str, second[1])),
                    "gradient": list(map(str, gradient)),
                    "unit_basis": str(unit),
                    "mass_basis": str(weighted),
                    "statement": "Mass weighting preserves inertia within one subspace; finite-force rigid projections can select different subspaces.",
                },
                indent=2,
            )
        )
        break
else:
    raise AssertionError("no finite-force projection witness in the exact grid")
