#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.12"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Exact log-coordinate curvature of the configured MAP prior penalties.

The natural-coordinate priors include the change-of-variable Jacobian.
Parameter-independent normalizing constants do not affect the Hessian.
Multiplying a prior by its tie weight multiplies its curvature by that weight.
These identities concern exact real arithmetic inside the prior domain.
"""

import sympy as sp

if not __debug__:
    raise SystemExit("Verification requires assertions; omit -O and PYTHONOPTIMIZE.")

value, scale2, degrees, anchor, cauchy_scale2 = sp.symbols(
    "value scale2 degrees anchor cauchy_scale2", positive=True
)
location = sp.Symbol("location", real=True)


def log_curvature(expression, exponent=sp.Integer(1)):
    """Differentiate twice when value = exp(exponent * log_parameter)."""
    return sp.simplify(
        exponent * value * sp.diff(exponent * value * sp.diff(expression, value), value)
    )


def verify(name, expression, expected, exponent=sp.Integer(1)):
    difference = sp.factor(log_curvature(expression, exponent) - expected)
    assert difference == 0, (name, difference)
    print(f"{name}: exact curvature identity")


offset = value - location
denominator = degrees * scale2 + offset**2
student_curvature = (
    (degrees + 1)
    * value
    * ((2 * value - location) * degrees * scale2 - location * offset**2)
    / denominator**2
)
verify(
    "configured Student-t length scale",
    (degrees + 1) * sp.log(denominator) / 2 - sp.log(value),
    student_curvature,
)
verify(
    "configured square-root Student-t magnitude",
    (degrees + 1) * sp.log(denominator) / 2 - sp.log(value),
    student_curvature / 4,
    sp.Rational(1, 2),
)
verify(
    "configured Gaussian length scale",
    offset**2 / (2 * scale2) - sp.log(value),
    value * (2 * value - location) / scale2,
)
verify(
    "default half-Cauchy magnitude",
    sp.log(1 + value / cauchy_scale2) - sp.log(value) / 2,
    cauchy_scale2 * value / (cauchy_scale2 + value) ** 2,
)
ratio2 = value**2 / anchor**2
verify(
    "default anchored half-Student-t length scale",
    (degrees + 1) * sp.log(1 + ratio2 / (degrees * scale2)) / 2
    - sp.log(value)
    + sp.log(anchor),
    2 * degrees * (degrees + 1) * scale2 * ratio2 / (degrees * scale2 + ratio2) ** 2,
)
log_parameter = sp.Symbol("log_parameter", real=True)
lognormal = (log_parameter - location) ** 2 / (2 * scale2)
assert sp.diff(lognormal, log_parameter, 2) == 1 / scale2
print("configured log-normal magnitude: exact curvature identity")

weight, direction = sp.symbols("weight direction", real=True)
penalty = (degrees + 1) * sp.log(denominator) / 2 - sp.log(value)
assert (
    sp.simplify(
        log_curvature(weight * penalty) * direction**2
        - weight * student_curvature * direction**2
    )
    == 0
)
print("tie-weighted directional curvature: exact identity")
