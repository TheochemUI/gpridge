#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.12"]
# ///
"""Symbolic checks for the GP-OIE CI posterior Bayes-risk rule."""

import sympy as sp


mu_i, mu_j, shift = sp.symbols("mu_i mu_j shift", real=True)
scale = sp.symbols("scale", positive=True)
var_i, var_j = sp.symbols("var_i var_j", positive=True)
z = sp.symbols("z", real=True)

sqrt2 = sp.sqrt(2)
margin = (mu_i - mu_j) / sp.sqrt(var_i + var_j)

if sp.simplify(
    ((mu_i + shift) - (mu_j + shift)) / sp.sqrt(var_i + var_j) - margin
) != 0:
    raise SystemExit("pairwise posterior margin is not translation invariant")

scaled_margin = (scale * mu_i - scale * mu_j) / sp.sqrt(
    scale**2 * (var_i + var_j)
)
if sp.simplify(scaled_margin - margin) != 0:
    raise SystemExit("pairwise posterior margin is not positive-scale invariant")

d_challenge_d_margin = sp.diff(sp.erfc(z / sqrt2) / 2, z)
if sp.simplify(
    d_challenge_d_margin
    + sp.exp(-(z**2) / 2) / sp.sqrt(2 * sp.pi)
) != 0:
    raise SystemExit("Gaussian challenger probability derivative is wrong")

two_arm_risk_gap = sp.simplify(
    sp.erfc(-z / sqrt2) / 2 - sp.erfc(z / sqrt2) / 2
)
if sp.simplify(sp.expand_func(two_arm_risk_gap - sp.erf(z / sqrt2))) != 0:
    raise SystemExit("two-arm Bayes-risk gap is not erf(margin/sqrt(2))")

print("GP-OIE CI Bayes-risk rule is scale-free and monotone")
