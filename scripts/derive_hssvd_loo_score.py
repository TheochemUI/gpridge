#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.12"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
"""Derive the HS-SVD Gaussian leave-one-out predictive score.

Run with:
    uv run --script scripts/derive_hssvd_loo_score.py

The objective is predictive quality under uncertainty, not type-II MAP/NLML as
an end in itself.  For a joint Gaussian observation vector y with covariance
C = K + sigma2 I, the exact leave-one-out predictive density has closed form
from alpha = C^{-1} y and q_i = (C^{-1})_ii:

    y_i | y_-i ~ N(y_i - alpha_i/q_i, 1/q_i).

HS-SVD supplies alpha and q_i from K = Psi diag(S^2) Psi^T with cond(Psi)=1,
so the score is available without a dense inverse.  DOI anchors are managed in
the gpr_optim_jcim OokCite collection:

    Vehtari, Gelman & Gabry, Stat. Comput. 2017, doi:10.1007/s11222-016-9696-4.
    Gneiting & Raftery, JASA 2007, doi:10.1198/016214506000001437.
"""

from __future__ import annotations

import sympy as sp


def check_zero(name: str, expr: sp.Expr) -> None:
    reduced = sp.factor(sp.simplify(expr))
    if reduced != 0:
        raise AssertionError(f"{name} did not simplify to zero: {reduced}")


def derive_two_point_loo() -> None:
    k11, k22, k12, y1, y2 = sp.symbols("k11 k22 k12 y1 y2", real=True)
    C = sp.Matrix([[k11, k12], [k12, k22]])
    y = sp.Matrix([y1, y2])
    Cinv = C.inv()
    alpha = Cinv * y

    mu_1_given_2 = k12 * y2 / k22
    var_1_given_2 = k11 - k12**2 / k22
    q1 = Cinv[0, 0]
    check_zero("loo_variance_inverse", var_1_given_2 - 1 / q1)
    check_zero("loo_mean_from_alpha", mu_1_given_2 - (y1 - alpha[0] / q1))

    residual = y1 - mu_1_given_2
    mahal = residual**2 / var_1_given_2
    check_zero("loo_mahalanobis_from_alpha", mahal - alpha[0] ** 2 / q1)


def derive_hssvd_inverse_diagonal() -> None:
    theta, s1, s2, sig2 = sp.symbols("theta s1 s2 sigma2", positive=True)
    c = sp.cos(theta)
    s = sp.sin(theta)
    Psi = sp.Matrix([[c, -s], [s, c]])
    S2 = sp.diag(s1**2, s2**2)
    C = Psi * S2 * Psi.T + sig2 * sp.eye(2)
    Cinv = sp.simplify(C.inv())
    shrink = sp.diag(
        s1**2 / (s1**2 + sig2),
        s2**2 / (s2**2 + sig2),
    )
    hssvd_inv = (sp.eye(2) - Psi * shrink * Psi.T) / sig2
    for i in range(2):
        for j in range(2):
            check_zero(f"hssvd_inverse[{i},{j}]", Cinv[i, j] - hssvd_inv[i, j])

    diag_formula = sp.Matrix(
        [
            (1 - sum(Psi[i, j] ** 2 * shrink[j, j] for j in range(2))) / sig2
            for i in range(2)
        ]
    )
    for i in range(2):
        check_zero(f"hssvd_inverse_diag[{i}]", Cinv[i, i] - diag_formula[i])


def derive_loo_directional_derivative() -> None:
    alpha, q, dalpha, dq = sp.symbols("alpha q dalpha dq", positive=True)
    t = sp.symbols("t", real=True)
    loo = sp.Rational(1, 2) * (
        sp.log(2 * sp.pi) - sp.log(q + t * dq)
        + (alpha + t * dalpha) ** 2 / (q + t * dq)
    )
    dloo = sp.diff(loo, t).subs(t, 0)
    formula = sp.Rational(1, 2) * (
        (-1 / q - alpha**2 / q**2) * dq + 2 * alpha * dalpha / q
    )
    check_zero("loo_directional_derivative", dloo - formula)


def derive_hssvd_inverse_sandwich_diagonal() -> None:
    theta, s1, s2, sig2 = sp.symbols("theta s1 s2 sigma2", positive=True)
    d00, d01, d10, d11 = sp.symbols("d00 d01 d10 d11", real=True)
    c = sp.cos(theta)
    s = sp.sin(theta)
    U = sp.Matrix([[c, -s], [s, c]])
    D = sp.Matrix([[d00, d01], [d10, d11]])
    rho = sp.diag(
        s1**2 / (s1**2 + sig2),
        s2**2 / (s2**2 + sig2),
    )
    A = (sp.eye(2) - U * rho * U.T) / sig2
    Urho = U * rho
    expanded = (
        D
        - Urho * U.T * D
        - D * Urho * U.T
        + Urho * (U.T * D * U) * Urho.T
    ) / sig2**2
    dense = A * D * A
    for i in range(2):
        check_zero(
            f"hssvd_inverse_sandwich_diag[{i}]",
            dense[i, i] - expanded[i, i],
        )


def main() -> None:
    derive_two_point_loo()
    derive_hssvd_inverse_diagonal()
    derive_loo_directional_derivative()
    derive_hssvd_inverse_sandwich_diagonal()
    print("HSSVD_LOO_SCORE_DERIVATION_PASS=True")


if __name__ == "__main__":
    main()
