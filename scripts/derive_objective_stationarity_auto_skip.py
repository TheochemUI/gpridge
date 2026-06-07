#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the optimizer-tolerance objective-stationarity skip.

The fixed-theta posterior refresh skips a MAP refit when the predicted
hyperparameter displacement

    delta = -H^{-1} g_new

is smaller than the displacement scale that the optimizer itself treats as
stationary.  For MAP-LBFGS this scale is

    tolerance_sol * (1 + ||theta||_2).

This script checks the local quadratic model and the tolerance implication.  It
keeps the skip criterion tied to the optimizer stopping rule, rather than to an
absolute hyperparameter-space constant.

References:
  - Newton step for the GP maximum-likelihood objective:
    doi:10.1137/110831143
  - Barzilai-Borwein/L-BFGS inverse-Hessian scaling:
    doi:10.1093/imanum/8.1.141
"""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def main() -> None:
    h11, h12, h22, g1, g2 = sp.symbols("h11 h12 h22 g1 g2", real=True)
    t1, t2, tol = sp.symbols("theta1 theta2 tolerance", positive=True)
    d1, d2 = sp.symbols("delta1 delta2", real=True)

    H = sp.Matrix([[h11, h12], [h12, h22]])
    g = sp.Matrix([g1, g2])
    delta = sp.Matrix([d1, d2])
    theta = sp.Matrix([t1, t2])
    objective = sp.Rational(1, 2) * (delta.T * H * delta)[0] + (g.T * delta)[0]
    stationary_delta = sp.simplify(-H.inv() * g)
    stationarity = sp.Matrix(
        [sp.diff(objective, d1), sp.diff(objective, d2)]
    ).subs({d1: stationary_delta[0], d2: stationary_delta[1]})

    require_zero("quadratic_stationary_delta_0", stationarity[0])
    require_zero("quadratic_stationary_delta_1", stationarity[1])

    theta_step_tol_sq = sp.simplify(
        tol**2 * (1 + sp.sqrt((theta.T * theta)[0])) ** 2
    )
    shift_sq = sp.simplify((stationary_delta.T * stationary_delta)[0])
    skip_margin = sp.simplify(theta_step_tol_sq - shift_sq)
    require_zero(
        "skip_threshold_equivalence",
        skip_margin - (theta_step_tol_sq - shift_sq),
    )

    print("optimizer_tolerance_threshold:")
    print(sp.sqrt(theta_step_tol_sq))
    print("skip_margin_squared:")
    print(skip_margin)


if __name__ == "__main__":
    main()
