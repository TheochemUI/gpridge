"""Symbolic checks for the closed-form profiled Gaussian likelihood."""

# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers

import sympy as sp


def test_profiled_constant_mean_completes_the_weighted_square():
    a, b, x, y, c = sp.symbols("a b x y c", nonzero=True, real=True)
    mean = (a * x + b * y) / (a + b)
    residual = a * (x - c) ** 2 + b * (y - c) ** 2
    profiled = a * (x - mean) ** 2 + b * (y - mean) ** 2
    assert sp.simplify(residual - profiled - (a + b) * (c - mean) ** 2) == 0


def test_matrix_gls_mean_completes_the_square():
    """Arbitrary-observation GLS identity used by the Lean matrix theorem."""
    k = sp.Matrix([[5, 1, 0], [1, 4, 1], [0, 1, 3]])
    precision = k.inv()
    ones = sp.ones(3, 1)
    y = sp.Matrix(sp.symbols("y0:3", real=True))
    c = sp.symbols("c", real=True)
    mean = (ones.T * precision * y)[0] / (ones.T * precision * ones)[0]
    residual = y - c * ones
    profiled = y - mean * ones
    lhs = (residual.T * precision * residual)[0]
    rhs = (profiled.T * precision * profiled)[0] + (c - mean) ** 2 * (
        ones.T * precision * ones
    )[0]
    assert sp.simplify(lhs - rhs) == 0


def test_profiled_signal_variance_is_the_likelihood_stationary_point():
    n, q, signal_variance = sp.symbols(
        "n q signal_variance", positive=True, real=True
    )
    nlml = n * sp.log(signal_variance) / 2 + q / (2 * signal_variance)
    stationary = sp.solve(sp.diff(nlml, signal_variance), signal_variance)
    assert stationary == [q / n]
    assert sp.simplify(sp.diff(nlml, signal_variance).subs(signal_variance, q / n)) == 0
    assert sp.simplify(sp.diff(nlml, signal_variance, 2).subs(signal_variance, q / n)) == n**3 / (2 * q**2)
