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


def test_profiled_signal_variance_is_the_likelihood_stationary_point():
    n, q, signal_variance = sp.symbols(
        "n q signal_variance", positive=True, real=True
    )
    nlml = n * sp.log(signal_variance) / 2 + q / (2 * signal_variance)
    stationary = sp.solve(sp.diff(nlml, signal_variance), signal_variance)
    assert stationary == [q / n]
    assert sp.simplify(sp.diff(nlml, signal_variance).subs(signal_variance, q / n)) == 0
    assert sp.simplify(sp.diff(nlml, signal_variance, 2).subs(signal_variance, q / n)) == n**3 / (2 * q**2)
