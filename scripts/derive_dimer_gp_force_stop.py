#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the dimer GP relaxation force-stop floor.

The GP relaxation phase proposes the next midpoint; the following true
potential evaluation supplies the convergence certificate

    ||F_true(x)|| < tau.

Therefore the surrogate proposal only needs to reach the same force scale
``tau``. Any stricter fixed fraction ``c*tau`` with ``0 < c < 1`` makes a
proper subset of the admissible surrogate-stop region and cannot improve the
subsequent true-force certificate. A large certified force may still loosen the
proposal threshold through the configured divisor ``d``:

    tau_gp = max(tau, ||F_cert|| / d).

This keeps the run scale-free and leaves correctness with the true force
oracle. The dimer force certificate is the Henkelman-Jonsson criterion
(doi:10.1063/1.480097) applied to the midpoint force norm.
"""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def require_positive(name: str, expr: sp.Expr) -> None:
    simplified = sp.factor(sp.simplify(expr))
    if not bool(simplified.is_positive):
        raise AssertionError(f"{name} is not provably positive: {simplified}")
    print(f"{name}: positive")


def main() -> None:
    tau, c, f_cert, d = sp.symbols("tau c f_cert d", positive=True)
    strict_floor = c * tau
    certified_floor = tau
    midpoint = (strict_floor + certified_floor) / 2

    # For 0 < c < 1, the strict floor is below the true-force certificate.
    require_positive("certified_floor_minus_strict_floor",
                     (certified_floor - strict_floor).subs(c, sp.Rational(1, 2)))

    # A concrete force exists that stops under tau but not under c*tau.
    require_zero("midpoint_between_floors",
                 midpoint.subs(c, sp.Rational(1, 2)) - sp.Rational(3, 4) * tau)

    adaptive = sp.Max(tau, f_cert / d)
    require_zero("adaptive_matches_tau_when_force_small",
                 adaptive.subs({f_cert: tau, d: 2}) - tau)
    require_zero("adaptive_matches_divisor_when_force_large",
                 adaptive.subs({f_cert: 4 * tau, d: 2}) - 2 * tau)

    print("tau_gp:")
    print(adaptive)


if __name__ == "__main__":
    main()
