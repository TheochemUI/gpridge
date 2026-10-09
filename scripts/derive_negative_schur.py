#!/usr/bin/env python3
"""Exact block congruence and the known-mode probe counterexample."""

import sympy as sp

if not __debug__:
    raise RuntimeError("assertions must be enabled")

a = sp.Symbol("a", nonzero=True, real=True)
b, c, d, e, f = sp.symbols("b c d e f", real=True)
h = sp.Matrix([[a, b, c], [b, d, e], [c, e, f]])
t = sp.Matrix([[1, -b / a, -c / a], [0, 1, 0], [0, 0, 1]])
s = h[1:, 1:] - h[1:, :1] * h[:1, 1:] / a
expected = sp.diag(a, s)
assert (t.T * h * t - expected).applyfunc(sp.simplify) == sp.zeros(3)
assert t.det() == 1

counterexample = sp.diag(-1, 1, 3, -4)
counterexample[0, 2] = counterexample[2, 0] = sp.Rational(1, 8)
schur = counterexample[1:, 1:] + counterexample[1:, :1] * counterexample[:1, 1:]
assert schur == sp.diag(1, sp.Rational(193, 64), -4)
assert (counterexample[:3, :3] + 4 * sp.eye(3)).is_positive_definite
assert counterexample[:3, :3].det() < 0
assert counterexample[:3, :3].eigenvals().keys() == {
    1,
    1 - sp.sqrt(257) / 8,
    1 + sp.sqrt(257) / 8,
}

coupled = sp.Matrix([[-1, 2], [2, -1]])
lift = sp.Matrix([2, 1])
assert (lift.T * coupled * lift)[0] == 3
assert (sp.Matrix([1, 0]).T * coupled * lift)[0] == 0
print("negative Schur congruence, inertia witness and probe ordering verified")
