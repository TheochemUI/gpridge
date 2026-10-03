#!/usr/bin/env python3
"""Exact identities for a separate constant-kernel Cholesky update."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main():
    a = sp.Symbol("a", positive=True)
    u, p, q, v, w = sp.symbols("u p q v w", real=True)
    radius = sp.sqrt(a * a + u * u)
    rotation = sp.Matrix([[a, u], [-u, a]]) / radius
    assert sp.simplify(rotation.T * rotation - sp.eye(2)) == sp.zeros(2)
    assert sp.simplify(rotation * sp.Matrix([a, u])) == sp.Matrix([radius, 0])
    rows = sp.Matrix([[a, p, q], [u, v, w]])
    transformed = rotation * rows
    assert sp.simplify(transformed.T * transformed - rows.T * rows) == sp.zeros(3)

    # The row rotations eliminate the appended row of [L.T; update.T].
    lower = sp.Matrix([[a, 0], [p, q]])
    update = sp.Matrix([u, v])
    stacked = lower.T.col_join(update.T)
    assert sp.expand(
        stacked.T * stacked - lower * lower.T - update * update.T
    ) == sp.zeros(2)

    eta, noise, constant = sp.symbols("eta noise constant", nonnegative=True)
    base = lower * lower.T
    channel = sp.Matrix([1, 0])
    kernel = base + constant * channel * channel.T
    full = kernel + eta * sp.diag(*kernel.diagonal()) + noise * sp.eye(2)
    separated = base + eta * sp.diag(*base.diagonal()) + noise * sp.eye(2)
    separated += eta * constant * sp.diag(*channel)
    separated += constant * channel * channel.T
    assert sp.expand(full - separated) == sp.zeros(2)
    print("5 exact constant-kernel factor and regularization identities passed")


if __name__ == "__main__":
    main()
