#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive variance-only reductions for generic OIE acquisition helpers."""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def require_positive(name: str, expr: sp.Expr) -> None:
    simplified = sp.factor(sp.together(sp.simplify(expr)))
    if not simplified.is_positive:
        raise AssertionError(f"{name} is not positive: {simplified}")
    print(f"{name}: positive")


def main() -> None:
    v, sigma_n_sq = sp.symbols("v sigma_n_sq", positive=True)
    sigma = sp.symbols("sigma", positive=True)
    drift_label = sp.symbols("drift_label")

    diagonal_imspe_gain = v**2 / (v + sigma_n_sq)
    posterior_risk_utility = diagonal_imspe_gain
    imspe_gradient = sp.diff(diagonal_imspe_gain, v)
    require_zero(
        "diagonal_imspe_gradient",
        imspe_gradient - (v * (v + 2 * sigma_n_sq)) / (v + sigma_n_sq) ** 2,
    )
    require_positive("diagonal_imspe_monotone", imspe_gradient)
    require_zero(
        "posterior_risk_has_no_drift_label_reward",
        sp.diff(posterior_risk_utility, drift_label),
    )

    zero_noise_gain = sp.simplify(diagonal_imspe_gain.subs(sigma_n_sq, 0))
    require_zero("zero_noise_diagonal_imspe_is_variance", zero_noise_gain - v)

    z = sp.Integer(0)
    phi_at_zero = sp.exp(-z**2 / 2) / sp.sqrt(2 * sp.pi)
    neutral_ei = sigma * phi_at_zero
    require_zero("neutral_mean_ei", neutral_ei - sigma / sp.sqrt(2 * sp.pi))
    require_positive("neutral_mean_ei_monotone", sp.diff(neutral_ei, sigma))

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
