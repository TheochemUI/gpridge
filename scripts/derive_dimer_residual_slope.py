#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13,<2"]
# ///
"""Check the descent condition used to globalize a dimer proposal."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main():
    a = sp.Symbol("a", nonnegative=True)
    h00, h01, h11 = sp.symbols("h00 h01 h11", real=True)
    hessian = sp.Matrix([[h00, h01], [h01, h11]])
    gradient = sp.Matrix(sp.symbols("g0 g1", real=True))
    step = sp.Matrix(sp.symbols("s0 s1", real=True))
    reflection = sp.diag(-1, 1)
    residual = reflection * (gradient + a * hessian * step)
    merit = residual.dot(residual) / 2
    assert sp.expand(sp.diff(merit, a).subs(a, 0) - gradient.dot(hessian * step)) == 0

    # Transverse descent at a higher-index point increases the force norm
    # for every positive step length, including every backtracking trial.
    hessian = sp.diag(-2, -1)
    gradient = sp.Matrix([sp.Rational(1, 10), 1])
    step = -reflection * gradient
    change = sp.expand(
        (
            (gradient + a * hessian * step).dot(gradient + a * hessian * step)
            - gradient.dot(gradient)
        )
        / 2
    )
    assert change == sp.Rational(49, 50) * a + sp.Rational(13, 25) * a**2
    assert gradient.dot(step) == -sp.Rational(99, 100)

    # At an index-one quadratic the same dimer direction has negative
    # initial slope. A large step can overshoot but contraction finds descent.
    hessian = sp.diag(-2, 1)
    change = sp.expand(
        (
            (gradient + a * hessian * step).dot(gradient + a * hessian * step)
            - gradient.dot(gradient)
        )
        / 2
    )
    assert sp.diff(change, a).subs(a, 0) == -sp.Rational(51, 50)
    assert change.subs(a, 4) > 0
    assert change.subs(a, 1) < 0

    # The anchored model compares force changes. Common latent error cancels;
    # two independent likelihood errors contribute twice their variance.
    v0, v1, cross, noise = sp.symbols("v0 v1 cross noise", real=True)
    covariance = sp.Matrix([[v0 + noise, cross], [cross, v1 + noise]])
    contrast = sp.Matrix([-1, 1])
    assert sp.expand((contrast.T * covariance * contrast)[0]) == (
        v0 + v1 - 2 * cross + 2 * noise
    )
    g0, g1, bias = sp.symbols("g0 g1 bias", real=True)
    assert sp.expand((g1 + bias) - (g0 + bias)) == g1 - g0
    print("Dimer residual slope and global non-descent counterexample: exact")
    print("Force-change covariance and cancellation of common bias: exact")


if __name__ == "__main__":
    main()
