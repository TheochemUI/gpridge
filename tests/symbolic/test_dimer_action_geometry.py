"""Equal dimer modes and decisions do not identify a translation geometry."""

import sympy as sp

x, y, bias, alpha = sp.symbols("x y bias alpha", real=True)
energy = -(x**2) / 2 + y**2 / 2 + bias * y
gradient = sp.Matrix([sp.diff(energy, q) for q in (x, y)])
hessian = sp.hessian(energy, (x, y))
mode = sp.Matrix([1, 0])
reflection = sp.eye(2) - 2 * mode * mode.T
step = -alpha * reflection * gradient.subs({x: 0, y: 0})
assert hessian == sp.diag(-1, 1)
assert hessian * mode == -mode
assert step == sp.Matrix([0, -alpha * bias])
first = step.subs({alpha: sp.Rational(1, 10), bias: 1})
second = step.subs({alpha: sp.Rational(1, 10), bias: 2})
assert first == sp.Matrix([0, -sp.Rational(1, 10)])
assert second == sp.Matrix([0, -sp.Rational(1, 5)])
assert (second - first).norm() == sp.Rational(1, 10)
print("Equal Hessians and modes produce distinct dimer trial coordinates.")
