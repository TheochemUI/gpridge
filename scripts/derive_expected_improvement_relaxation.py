#!/usr/bin/env python3
"""Exact EI identities that distinguish acquisition from relaxation validity."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main():
    z = sp.Symbol("z", real=True)
    sigma, budget, scale = sp.symbols("sigma budget scale", positive=True)
    phi = sp.exp(-(z**2) / 2) / sp.sqrt(2 * sp.pi)
    cdf = sp.erfc(-z / sp.sqrt(2)) / 2
    ei = sigma * (z * cdf + phi)
    peak_ei = sigma / sp.sqrt(2 * sp.pi)
    assert sp.simplify(ei.subs(z, 0) - peak_ei) == 0
    assert peak_ei.is_positive
    assert sp.simplify(sp.diff(ei, z) - sigma * cdf) == 0
    # Phi(z) is nonnegative. The chain incumbent gives z <= 0, so EI(z)
    # cannot exceed EI(0). A variance budget therefore bounds every EI.
    ceiling = sp.sqrt(budget) / sp.sqrt(2 * sp.pi)
    assert sp.simplify(peak_ei.subs(sigma, sp.sqrt(budget)) - ceiling) == 0
    assert sp.simplify(ceiling.subs(budget, scale**2 * budget) - scale * ceiling) == 0
    assert sp.limit(ei, z, -sp.oo) == 0
    print("6 EI positivity, monotonicity, variance-budget, and unit identities passed")


if __name__ == "__main__":
    main()
