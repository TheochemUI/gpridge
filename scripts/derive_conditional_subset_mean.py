#!/usr/bin/env python3
"""Exact conditional mean expansion with a selected background covariance."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main():
    query = sp.Matrix(1, 3, sp.symbols("q0:3"))
    alpha = sp.Matrix(3, 1, sp.symbols("a0:3"))
    selection = sp.Matrix([[1, 0, 0], [0, 0, 1]])
    projected = sp.Matrix(2, 2, sp.symbols("p0:4"))
    added = sp.Matrix(1, 2, sp.symbols("k0:2"))
    weights = sp.Matrix(2, 1, sp.symbols("w0:2"))
    embedded = selection.T * projected * weights
    expanded = query * (alpha - embedded) + added * weights
    conditional = query * alpha + (added - query * selection.T * projected) * weights
    assert (expanded - conditional).applyfunc(sp.expand) == sp.zeros(1, 1)
    assert embedded[1] == 0

    # A positive definite geometric covariance supplies a concrete mismatch
    # when the conditioning factor and the mean use different projections.
    covariance = sp.Matrix(4, 4, lambda i, j: sp.Rational(1, 2) ** abs(i - j))
    noise = sp.Rational(1, 10)
    background = covariance[:2, :2] + noise * sp.eye(2)
    alpha = background.inv() * sp.Matrix([1, -1])
    subset = covariance[:1, :1] + noise * sp.eye(1)
    prior_mean = (covariance[3:4, :2] * alpha)[0]
    residual = 2 - (covariance[2:3, :2] * alpha)[0]
    variance = 1 - (covariance[2:3, :1] * subset.inv() * covariance[:1, 2:3])[0]
    weight = residual / (variance + noise)
    cross = (
        covariance[3, 2] - (covariance[3:4, :1] * subset.inv() * covariance[:1, 2:3])[0]
    )
    correct = prior_mean + cross * weight
    full_cross = (
        covariance[3, 2]
        - (covariance[3:4, :2] * background.inv() * covariance[:2, 2:3])[0]
    )
    mismatched = prior_mean + full_cross * weight
    assert abs(correct - mismatched) > sp.Rational(1, 10)
    print(f"Selected mean: {correct}; mixed-projection mean: {mismatched}")
    print(f"Exact mixed-projection error: {mismatched - correct}")
    print("Conditional subset mean expansion verified.")


if __name__ == "__main__":
    main()
