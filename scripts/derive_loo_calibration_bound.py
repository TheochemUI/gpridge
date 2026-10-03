#!/usr/bin/env python3
"""Exact Cholesky bounds for leave-one-out variance calibration."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import json

import sympy as sp


def main():
    x, y, z = sp.symbols("x y z", positive=True)
    b, c, d = sp.symbols("b c d", real=True)
    factor = sp.Matrix([[x, 0, 0], [b, y, 0], [c, d, z]])
    inverse = factor.inv()
    precision = (factor * factor.T).inv()
    for i in range(3):
        tail = sum(inverse[j, i] ** 2 for j in range(i + 1, 3))
        assert sp.simplify(precision[i, i] - 1 / factor[i, i] ** 2 - tail) == 0

    alpha, diagonal, tail = sp.symbols("alpha diagonal tail", positive=True)
    q = diagonal**-2 + tail
    gap = (alpha * diagonal) ** 2 - alpha**2 / q
    expected = alpha**2 * diagonal**4 * tail / (1 + diagonal**2 * tail)
    assert sp.simplify(gap - expected) == 0
    assert expected.is_nonnegative

    # Each diagonal block of a triangular inverse depends only on that block.
    a0, a1, a2, a3 = sp.symbols("a0:4", positive=True)
    p, q, r, s, t, u = sp.symbols("p q r s t u", real=True)
    blocked = sp.Matrix([[a0, 0, 0, 0], [p, a1, 0, 0], [q, r, a2, 0], [s, t, u, a3]])
    inverse = blocked.inv()
    for start in (0, 2):
        block_inverse = blocked[start : start + 2, start : start + 2].inv()
        assert sp.simplify(
            inverse[start : start + 2, start : start + 2] - block_inverse
        ) == sp.zeros(2)
        for column in range(2):
            norm = sum(inverse[row, start + column] ** 2 for row in range(4))
            partial = sum(block_inverse[row, column] ** 2 for row in range(2))
            tail = sum(
                (inverse[row, start + column] ** 2 for row in range(start + 2, 4)),
                sp.S.Zero,
            )
            assert sp.simplify(norm - partial - tail) == 0
            assert tail.is_nonnegative
    print(
        json.dumps(
            {
                "inverse_diagonal_bound": True,
                "score_bound": True,
                "diagonal_block_inverse": True,
                "block_column_bound": True,
            }
        )
    )


if __name__ == "__main__":
    main()
