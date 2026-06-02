#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the finite-dimer rotation skip certificate.

The dimer method rotation stop uses the estimated angle

    omega = atan(F_rot / (2 |C|)) / 2,

where ``F_rot`` is the oriented rotational-force norm and ``C`` is the
finite-dimer curvature. For the dimer tolerance ``tau`` in the principal
range ``0 < tau < pi/4``, monotonicity of ``atan`` gives the equivalent
scale-free certificate

    F_rot / (2 |C|) <= tan(2 tau).

The C++ path evaluates the original ``omega <= tau`` equation directly so the
implementation stays tied to the dimer method criterion instead of an
additional tuned threshold. Reference: Henkelman and Jonsson, JCP 111, 7010
(1999), doi:10.1063/1.480097.
"""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def main() -> None:
    f_rot, curvature_abs, u = sp.symbols(
        "F_rot curvature_abs u", positive=True
    )

    ratio = f_rot / (2 * curvature_abs)
    omega = sp.atan(ratio) / 2

    # Use u = tan(2 tau), with 0 < 2 tau < pi/2, so tau = atan(u) / 2.
    tau_from_u = sp.atan(u) / 2
    threshold = sp.solve(sp.Eq(ratio, u), f_rot)[0]
    require_zero("boundary", omega.subs(f_rot, threshold) - tau_from_u)

    print("omega:")
    print(omega)
    print("threshold F_rot:")
    print(threshold)
    print("substitute u = tan(2 tau) for the dimer angle tolerance tau")


if __name__ == "__main__":
    main()
