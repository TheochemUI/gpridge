#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Symbolic checks for exact GP MAP optimizer substitutions.

The MAP optimizer can change from SCG to a line-search quasi-Newton method
without changing the GP objective or the HS-SVD posterior solve. The identities
checked here are the algebra that must stay invariant:

* the exact Gaussian negative log marginal likelihood gradient,
* the objective-stationarity shift ``delta = -H^{-1} g``, and
* the scalar Barzilai-Borwein inverse-Hessian seed
  ``H0 = s^T y / y^T y`` (doi:10.1093/imanum/8.1.141).

Run with:

    uv run scripts/derive_gp_map_optimizer.py
"""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def require_zero_matrix(name: str, expr: sp.MatrixBase) -> None:
    for i in range(expr.rows):
        for j in range(expr.cols):
            require_zero(f"{name}[{i},{j}]", expr[i, j])


def check_gp_nlml_gradient_identity() -> None:
    """d/dtheta NLML = 1/2 tr((K^-1 - alpha alpha^T) dK/dtheta)."""
    theta, rho = sp.symbols("theta rho", positive=True)
    y1, y2 = sp.symbols("y1 y2", real=True)

    C = sp.Matrix([[theta + 2, rho], [rho, theta + 3]])
    y = sp.Matrix([y1, y2])
    alpha = C.inv() * y
    C_theta = C.diff(theta)

    nlml = sp.Rational(1, 2) * (y.T * C.inv() * y)[0] + sp.Rational(
        1, 2
    ) * sp.log(C.det())
    direct_grad = sp.diff(nlml, theta)
    trace_grad = sp.Rational(1, 2) * sp.trace(
        (C.inv() - alpha * alpha.T) * C_theta
    )

    require_zero("gp_nlml_gradient_identity", direct_grad - trace_grad)


def check_stationarity_shift_identity() -> None:
    """The Newton shift makes the local quadratic stationary."""
    h11, h12, h22, g1, g2 = sp.symbols("h11 h12 h22 g1 g2", real=True)
    d1, d2 = sp.symbols("delta1 delta2", real=True)

    H = sp.Matrix([[h11, h12], [h12, h22]])
    g = sp.Matrix([g1, g2])
    delta = sp.Matrix([d1, d2])
    quadratic = sp.Rational(1, 2) * (delta.T * H * delta)[0] + (g.T * delta)[0]
    stationarity = sp.Matrix([sp.diff(quadratic, d1), sp.diff(quadratic, d2)])
    predicted_shift = sp.simplify(-H.inv() * g)

    require_zero_matrix(
        "stationarity_shift",
        stationarity.subs({d1: predicted_shift[0], d2: predicted_shift[1]}),
    )


def check_bb_inverse_seed_identity() -> None:
    """Scalar H0 minimizes ||H0 y - s||^2, giving the BB inverse scale."""
    s1, s2, y1, y2, h0 = sp.symbols("s1 s2 y1 y2 h0", real=True)
    s = sp.Matrix([s1, s2])
    y = sp.Matrix([y1, y2])

    secant_misfit = ((h0 * y - s).T * (h0 * y - s))[0]
    first_order = sp.diff(secant_misfit, h0)
    h0_star = sp.simplify((s.T * y)[0] / (y.T * y)[0])

    require_zero("bb_inverse_seed_first_order", first_order.subs(h0, h0_star))


if __name__ == "__main__":
    check_gp_nlml_gradient_identity()
    check_stationarity_shift_identity()
    check_bb_inverse_seed_identity()
