"""Exact check that transporting search directions does not transport signs."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as sp

t = sp.symbols("t", real=True)
constraint = sp.Matrix([1, t, 0, 0])
projector = sp.eye(4) - constraint * constraint.T / (constraint.T * constraint)[0]
previous = sp.eye(4)[:, 1:3]
transported = projector * previous
hessian = sp.diag(1, -2, -1, 3)
assert sp.simplify(constraint.T * transported) == sp.zeros(1, 2)
measured = sp.simplify(transported.T * hessian * transported)
assert measured == sp.diag((t**2 - 2) / (1 + t**2) ** 2, -1)
assert measured.subs(t, sp.Rational(1, 4)).is_negative_definite
assert not measured.subs(t, 2).is_negative_definite
print(
    json.dumps(
        {
            "physical_projection_exact": True,
            "retained_plane_is_a_proposal_only": True,
            "negative_compression_nearby": str(measured.subs(t, sp.Rational(1, 4))),
            "compression_can_change_sign": str(measured.subs(t, 2)),
            "oracle_calls": 0,
        },
        indent=2,
    )
)
