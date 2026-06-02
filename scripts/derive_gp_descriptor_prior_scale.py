#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Symbolic check for descriptor-space GP length-scale prior width.

The SExp kernel uses inverse-distance descriptor coordinates phi, not raw
Cartesian distance. If z = (phi - mu_phi) / s_phi and ell = s_phi * lam,
then the exponent is invariant:

    ((phi_i - phi_j) / ell)^2 = ((z_i - z_j) / lam)^2.

The Bayesian bracketing prior for ell therefore has width s_phi and variance
s_phi^2. This is the same descriptor statistic that seeds the kernel length
scale, so no Cartesian range divisor is needed.

Run with:

    uv run scripts/derive_gp_descriptor_prior_scale.py
"""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def main() -> None:
    phi_i, phi_j, mu_phi, s_phi, ell, lam = sp.symbols(
        "phi_i phi_j mu_phi s_phi ell lam", positive=True
    )

    z_i = (phi_i - mu_phi) / s_phi
    z_j = (phi_j - mu_phi) / s_phi
    raw_exponent = ((phi_i - phi_j) / ell) ** 2
    scaled_exponent = ((z_i - z_j) / lam) ** 2

    require_zero(
        "descriptor_scale_invariant_exponent",
        raw_exponent.subs({ell: s_phi * lam}) - scaled_exponent,
    )
    require_zero(
        "descriptor_prior_variance",
        (ell**2).subs({ell: s_phi * lam}) - (s_phi * lam) ** 2,
    )


if __name__ == "__main__":
    main()
