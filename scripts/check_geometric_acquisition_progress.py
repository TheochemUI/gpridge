#!/usr/bin/env python3
"""Exact witness for a trust frontier that CI-only sampling cannot release."""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp


def main():
    radius = sp.Rational(1, 2)
    frontier = sp.S.One
    ci_half_width = sp.Rational(1, 4)
    ci_row = sp.symbols("ci_row", real=True)
    distance = frontier - ci_row
    # Every CI row in this interval stays outside the frontier's trust ball.
    assert sp.solve_univariate_inequality(distance > radius, ci_row) == (
        ci_row < sp.Rational(1, 2)
    )
    assert ci_half_width < sp.Rational(1, 2)
    assert distance.subs(ci_row, ci_half_width) == sp.Rational(3, 4)
    assert abs(frontier - frontier) < radius
    print(
        "CI-neighbourhood rows retain the blocking distance; a frontier row releases it."
    )


if __name__ == "__main__":
    main()
