"""A measured Ritz residual stays independent under a positive metric."""

import json

import sympy as s

rotation = s.eye(4)
rotation[1:3, 1:3] = s.Matrix([[s.Rational(3, 5), -s.Rational(4, 5)],
                              [s.Rational(4, 5), s.Rational(3, 5)]])
basis = rotation[:, :2]
projector = s.eye(4) - basis * basis.T
residual = projector * s.Matrix([1, 2, 3, 4])
w = s.symbols("w0:4", positive=True)
metric = rotation * s.diag(*w) * rotation.T
direction = projector * metric * residual
assert s.simplify(basis.T * direction) == s.zeros(2, 1)
assert s.simplify(residual.dot(direction) - residual.dot(metric * residual)) == 0
assert s.simplify(residual.dot(direction)) == s.Rational(1, 25) * w[2] + 16 * w[3]

# Units enter only through a common positive factor in the prior spectrum.
scale, magnitude, largest = s.symbols("scale magnitude largest", positive=True)
assert s.cancel((scale * magnitude) / (scale * largest)) == magnitude / largest

# A coupled stiff coordinate must not determine the soft-mode probe.
hessian = s.diag(-4, 1, 10, 1)
hessian[1, 2] = hessian[2, 1] = 2
hessian[1, 3] = hessian[3, 1] = 1
probe = s.Matrix([0, 0, s.Rational(1, 5), 1])
ritz_basis = s.Matrix.hstack(s.eye(4)[:, 1], probe)
ritz = ritz_basis.T * hessian * ritz_basis
assert ritz.det() == -s.Rational(14, 25)
positive = hessian.copy()
positive[1, 1] = 5
assert (ritz_basis.T * positive * ritz_basis).det() > 0
print(json.dumps({"independent_direction": True,
                  "positive_residual_pairing": True,
                  "prior_unit_invariance": True,
                  "negative_ritz_witness_requires_measured_action": True}))
