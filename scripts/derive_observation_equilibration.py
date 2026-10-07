#!/usr/bin/env python3
"""Exact checks for joint energy/gradient scaling and independent stopping.

Run with SymPy. Every reported identity is asserted; failed checks exit nonzero.
The finite fixtures complement the arbitrary-dimension Lean matrix theorems.
"""

from __future__ import annotations

import json

import sympy as sp


def verify() -> dict[str, str]:
    checks: dict[str, str] = {}

    def equal(name: str, actual: sp.Expr, expected: sp.Expr) -> None:
        residual = sp.factor(actual - expected)
        if residual != 0:
            raise AssertionError(f"{name}: residual {residual}")
        checks[name] = "exact"

    # A nonsingular symmetric covariance and positive observation-unit scales.
    a, b, c = sp.symbols("a b c", real=True)
    w_e, w_g = sp.symbols("w_E w_G", positive=True)
    y_e, y_g, k_e, k_g = sp.symbols("y_E y_G k_E k_G", real=True)
    covariance = sp.Matrix([[a, b], [b, c]])
    weights = sp.diag(w_e, w_g)
    target = sp.Matrix([y_e, y_g])
    cross = sp.Matrix([k_e, k_g])
    scaled = weights * covariance * weights.T
    alpha = covariance.inv() * target
    alpha_scaled = scaled.inv() * weights * target
    for i in range(2):
        equal(f"alpha_transport_{i}", alpha_scaled[i], (weights.inv() * alpha)[i])
    equal(
        "posterior_mean", ((weights * cross).T * alpha_scaled)[0], (cross.T * alpha)[0]
    )
    equal(
        "posterior_covariance_reduction",
        ((weights * cross).T * scaled.inv() * weights * cross)[0],
        (cross.T * covariance.inv() * cross)[0],
    )
    equal(
        "quadratic_likelihood",
        ((weights * target).T * alpha_scaled)[0],
        (target.T * alpha)[0],
    )
    equal("determinant_transport", scaled.det(), weights.det() ** 2 * covariance.det())
    # For SPD C, this determinant identity gives NLML' = NLML + log(det W).
    equal(
        "likelihood_log_jacobian",
        sp.expand_log(sp.log(weights.det() ** 2)) / 2,
        sp.log(w_e) + sp.log(w_g),
    )
    theta = sp.symbols("theta", positive=True)
    equal(
        "parameter_dependent_jacobian", sp.diff(sp.log(theta * w_g), theta), 1 / theta
    )

    # A scalar regularizer in transformed units is heteroscedastic physically.
    jitter = sp.symbols("jitter", positive=True)
    unscaled_jitter = weights.inv() * (jitter * sp.eye(2)) * weights.inv().T
    equal("jitter_energy_units", unscaled_jitter[0, 0], jitter / w_e**2)
    equal("jitter_gradient_units", unscaled_jitter[1, 1], jitter / w_g**2)

    # Observation operators, including derivatives, receive their row's scale.
    x, xp, ell, variance = sp.symbols("x xp ell variance", positive=True)
    kernel = variance * sp.exp(-((x - xp) ** 2) / (2 * ell**2))
    scaled_ee = w_e**2 * kernel
    equal(
        "scaled_derivative_operator",
        (w_g / w_e) * sp.diff(scaled_ee, xp),
        w_e * w_g * sp.diff(kernel, xp),
    )
    equal(
        "physical_force_operator",
        -sp.diff(kernel, x),
        -variance * (xp - x) * sp.exp(-((x - xp) ** 2) / (2 * ell**2)) / ell**2,
    )

    # Distinct physical noise variances change inference, with separate scores.
    noise_e, noise_g = sp.symbols("noise_E noise_G", positive=True)
    noisy = sp.Matrix(
        [[2 + noise_e, sp.Rational(1, 3)], [sp.Rational(1, 3), 3 + noise_g]]
    )
    precision = noisy.inv()
    noisy_alpha = precision * target
    nlml = ((target.T * noisy_alpha)[0] + sp.log(noisy.det())) / 2
    for i, noise in enumerate((noise_e, noise_g)):
        equal(
            f"noise_score_{i}",
            sp.diff(nlml, noise),
            (precision[i, i] - noisy_alpha[i] ** 2) / 2,
        )

    # The conditional force residual and covariance account for E/G correlation.
    schur = c - b**2 / a
    conditional_residual = y_g - b * y_e / a
    equal(
        "conditional_quadratic",
        (target.T * alpha)[0],
        y_e**2 / a + conditional_residual**2 / schur,
    )
    equal("conditional_determinant", covariance.det(), a * schur)

    eps = sp.symbols("epsilon", positive=True)
    coordinate = sp.symbols("coordinate", real=True)
    ripple = eps * sp.sin(coordinate / eps**2)
    equal(
        "small_energy_large_force",
        -sp.diff(ripple, coordinate).subs(coordinate, 0),
        -1 / eps,
    )
    offset = sp.symbols("offset", real=True)
    equal(
        "force_offset_invariance",
        sp.diff(ripple + offset, coordinate),
        sp.diff(ripple, coordinate),
    )
    dimension, peak = sp.symbols("dimension peak", positive=True)
    equal("single_hot_component_mean_square", peak**2 / dimension * dimension, peak**2)
    # Equal energies at two distinct positions coexist with arbitrarily steep slopes.
    equal("constant_sample_energy_0", ripple.subs(coordinate, 0), 0)
    equal("constant_sample_energy_1", ripple.subs(coordinate, sp.pi * eps**2), 0)
    equal(
        "constant_sample_energy_nonzero_gradient",
        sp.diff(ripple, coordinate).subs(coordinate, sp.pi * eps**2),
        -1 / eps,
    )
    return checks


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True))
