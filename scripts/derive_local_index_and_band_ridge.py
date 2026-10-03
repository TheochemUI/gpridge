#!/usr/bin/env python3
"""Verify that a local saddle index is independent of a hidden band ridge."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main():
    t, y, z = sp.symbols("t y z", real=True)
    energy = -(t**2) + 12 * t**4 - 16 * t**6 + y**2 + z**2
    variables = (t, y, z)
    stationary = {t: 0, y: 0, z: 0}
    gradient = sp.Matrix([sp.diff(energy, q) for q in variables])
    assert gradient.subs(stationary) == sp.zeros(3, 1)
    assert sp.hessian(energy, variables).subs(stationary) == sp.diag(-2, 2, 2)
    assert energy.subs(stationary) == 0
    for sign in (-1, 1):
        assert energy.subs({t: sign, y: 0, z: 0}) == -5
        assert energy.subs({t: sp.Rational(sign, 2), y: 0, z: 0}) == sp.Rational(1, 4)
    print("Verified: stationary image, index one, lower endpoints, higher midpoints")


if __name__ == "__main__":
    main()
