#!/usr/bin/env python3
"""Exact Cholesky bounds for leave-one-out variance calibration."""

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
    q = diagonal ** -2 + tail
    gap = (alpha * diagonal) ** 2 - alpha**2 / q
    expected = alpha**2 * diagonal**4 * tail / (1 + diagonal**2 * tail)
    assert sp.simplify(gap - expected) == 0
    assert expected.is_nonnegative
    print(json.dumps({"inverse_diagonal_bound": True, "score_bound": True}))


if __name__ == "__main__":
    main()
