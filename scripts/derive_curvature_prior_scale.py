"""Derive a curvature proposal's scale and measured-column invariants."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as s

a = s.symbols("a", real=True)
p = s.Matrix(2, 2, s.symbols("p:4", real=True))
y = s.Matrix(2, 2, s.symbols("y:4", real=True))


def inner(x, z):
    return s.trace(x.T * z)


A, B, C = inner(p, p), inner(p, y), inner(y, y)
loss = inner(y - a * p, y - a * p)
assert s.expand(loss - (C - 2 * a * B + a**2 * A)) == 0
assert s.simplify(s.diff(loss, a).subs(a, B / A)) == 0
assert s.simplify(loss - loss.subs(a, B / A) - A * (a - B / A) ** 2) == 0

total_norm, total_product, column_norm, column_product = s.symbols("A B Aj Bj")
fitted = total_product / total_norm
leave_one_out = (total_product - column_product) / (total_norm - column_norm)
assert (
    s.simplify(
        leave_one_out
        - fitted
        - (fitted * column_norm - column_product) / (total_norm - column_norm)
    )
    == 0
)

q = s.Matrix(
    [[s.Rational(3, 5), -s.Rational(4, 5)], [s.Rational(4, 5), s.Rational(3, 5)]]
)
assert s.simplify(inner(q * p * q.T, q * y * q.T) - B) == 0
assert s.simplify(inner(q * p * q.T, q * p * q.T) - A) == 0

prior = s.Matrix([[2, 1, 3], [1, 4, 2], [3, 2, 7]])
basis = s.eye(3)[:, :2]
actions = s.Matrix([[-4, 2], [2, 1], [3, 5]])
residual = actions - a * prior * basis
measured = basis.T * residual
completion = (
    a * prior
    + residual * basis.T
    + basis * residual.T
    - basis * (measured + measured.T) * basis.T / 2
)
assert s.simplify(completion * basis - actions) == s.zeros(3, 2)
assert s.simplify(completion - completion.T) == s.zeros(3)
print(
    json.dumps(
        dict(
            least_squares_scale=True,
            global_loss_gap=True,
            orthogonal_invariance=True,
            measured_columns_unchanged=True,
        )
    )
)
