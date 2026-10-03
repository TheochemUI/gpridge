#!/usr/bin/env python3
"""Exact block-factor and affine energy/force covariance identities."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main():
    a, b, c = sp.symbols("a b c", positive=True)
    d, e, f, g, h = sp.symbols("d e f g h", real=True)
    lower = sp.Matrix([[a, 0], [d, b]])
    cross = sp.Matrix([[e], [f]])
    whitened = lower.inv() * cross
    trailing = (whitened.T * whitened)[0] + c**2
    factor = lower.row_join(sp.zeros(2, 1)).col_join(
        whitened.T.row_join(sp.Matrix([[c]]))
    )
    covariance = (
        (lower * lower.T)
        .row_join(cross)
        .col_join(cross.T.row_join(sp.Matrix([[trailing]])))
    )
    assert (factor * factor.T - covariance).applyfunc(sp.simplify) == sp.zeros(3)
    inverse = lower.inv().T * lower.inv()
    expected_inverse = inverse.row_join(sp.zeros(2, 1)).col_join(sp.zeros(1, 3))
    update = (inverse * cross).col_join(sp.Matrix([[-1]]))
    expected_inverse += update * update.T / c**2
    assert (covariance * expected_inverse - sp.eye(3)).applyfunc(
        sp.simplify
    ) == sp.zeros(3)

    x = sp.Matrix(sp.symbols("x0:3", real=True))
    y = sp.Matrix(sp.symbols("y0:3", real=True))
    jacobian = sp.Matrix([[1, g, 0], [h, 0, 1]])
    delta = jacobian * (x - y)
    kernel = a * sp.exp(-delta.dot(delta) / (2 * b**2))
    metric = jacobian.T * jacobian
    projected = jacobian.T * delta
    mixed = kernel * (metric / b**2 - projected * projected.T / b**4)
    for i in range(3):
        for j in range(3):
            assert (
                sp.simplify((sp.diff(kernel, x[i], y[j]) - mixed[i, j]) / kernel) == 0
            )
    print(
        "Cholesky border, inverse update and cached affine metric identities verified."
    )


if __name__ == "__main__":
    main()
