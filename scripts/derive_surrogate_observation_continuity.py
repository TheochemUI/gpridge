#!/usr/bin/env python3
"""Energy and force consistency at noisy training geometries."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main():
    x = sp.Symbol("x", real=True)
    energy_error = sp.Symbol("energy_error", positive=True)
    force_error = sp.Symbol("force_error", nonzero=True, real=True)
    mean = sp.exp(-(x**2) / 2)
    gradient = sp.diff(mean, x)
    observed_energy = mean.subs(x, 0) + energy_error
    assert sp.simplify(sp.limit(mean, x, 0) - observed_energy) == -energy_error
    assert sp.limit((mean - observed_energy) / x, x, 0, dir="+") == -sp.oo
    assert sp.limit((mean - observed_energy) / x, x, 0, dir="-") == sp.oo
    derivative = sp.limit((mean - mean.subs(x, 0)) / x, x, 0)
    assert derivative == gradient.subs(x, 0)
    assert sp.simplify(derivative - (gradient.subs(x, 0) + force_error)) == -force_error
    print("5 exact noisy-observation energy and gradient continuity identities passed")


if __name__ == "__main__":
    main()
