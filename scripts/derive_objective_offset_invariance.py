#!/usr/bin/env python3
"""Verify optimization identities under an additive objective constant."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main():
    x, offset = sp.symbols("x offset", real=True)
    curvature = sp.symbols("curvature", positive=True)
    energy = curvature * x**2 / 2
    shifted = energy + offset
    assert sp.diff(shifted, x) == sp.diff(energy, x)
    assert sp.diff(shifted, x, 2) == sp.diff(energy, x, 2)
    assert sp.solve(sp.diff(shifted, x), x) == [0]

    f0, f1, fmin, fmax, slope, alpha = sp.symbols(
        "f0 f1 fmin fmax slope alpha", real=True
    )
    assert sp.expand((f1 + offset) - (f0 + offset)) == f1 - f0
    assert sp.expand((fmax + offset) - (fmin + offset)) == fmax - fmin
    assert sp.expand((f1 + offset) - (f0 + offset + alpha * slope)) == (
        f1 - f0 - alpha * slope
    )

    # These dyadic changes are exactly representable in binary64.
    for constant, seed, hessian in [
        (2**26, sp.Rational(1, 4), 1),
        (2**16, sp.Rational(1, 2), sp.Rational(1, 2)),
    ]:
        value = constant + hessian * seed**2 / 2
        assert sp.Rational(float(value)) == value
        assert (
            sp.diff(shifted, x).subs({offset: constant, x: seed, curvature: hessian})
            == hessian * seed
        )
    print("Verified: gradient, Hessian, stationary point, Armijo and objective span")


if __name__ == "__main__":
    main()
