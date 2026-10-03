"""Exact Frobenius contraction of symmetric covariance blocks."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as sp

symbols = sp.symbols("w0:16")
weight = sp.Matrix(4, 4, symbols)
a, b, c, d, e, f = [sp.Matrix(2, 2, sp.symbols(f"{s}0:4")) for s in "abcdef"]
diagonal_first = (a + a.T) / 2
diagonal_second = (b + b.T) / 2
joint = diagonal_first.row_join(c).col_join(c.T.row_join(diagonal_second))


def dot(left, right):
    return sum(left.multiply_elementwise(right))


blocks = (
    dot(weight[:2, :2], diagonal_first)
    + dot(weight[2:, 2:], diagonal_second)
    + dot(weight[:2, 2:] + weight[2:, :2].T, c)
)
assert sp.expand(dot(weight, joint) - blocks) == 0
print(
    json.dumps(
        {
            "status": "proved",
            "sympy_version": sp.__version__,
            "weight_symmetry_required": False,
            "off_diagonal_pair": "<W_ab + transpose(W_ba), dK_ab>",
            "diagonal": "<W_aa, dK_aa>",
            "scope": "Exact block contraction; floating-point error is checked separately.",
        }
    )
)
