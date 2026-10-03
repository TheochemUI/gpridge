#!/usr/bin/env python3
"""Block identities for conditioning without unused query covariance blocks."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main():
    inverse = sp.Matrix(2, 2, sp.symbols("i0:4"))
    left = sp.Matrix(2, 1, sp.symbols("l0:2"))
    right = sp.Matrix(2, 2, sp.symbols("r0:4"))
    prior = sp.Matrix(3, 3, sp.symbols("k0:9"))
    joined = left.row_join(right)
    posterior = prior - joined.T * inverse * joined
    cross = prior[:1, 1:] - left.T * inverse * right
    assert sp.expand(posterior[:1, 1:] - cross) == sp.zeros(1, 2)

    weight = sp.Matrix(2, 1, sp.symbols("a0:2"))
    assert sp.expand(posterior[:1, 1:] * weight - cross * weight) == sp.zeros(1, 1)
    for entry in list(prior[:1, :1]) + list(prior[1:, 1:]):
        assert sp.diff((cross * weight)[0], entry) == 0

    c, s = sp.symbols("c s", real=True)
    psi = sp.Matrix([c, s])
    u, w = sp.symbols("u w", positive=True)
    remainder = sp.eye(2) - psi * psi.T
    factored_inverse = u * psi * psi.T + w * remainder.T * remainder
    projected = u * (psi.T * left).T * (psi.T * right)
    projected += w * (remainder * left).T * (remainder * right)
    assert sp.expand(left.T * factored_inverse * right - projected) == sp.zeros(1, 2)
    print("4 rectangular posterior, mean, independence, and spectral identities passed")


if __name__ == "__main__":
    main()
