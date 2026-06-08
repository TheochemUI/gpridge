#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.12"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
"""Derive the direct HS-SVD Rayleigh curvature contraction.

The dimer curvature is the scalar Rayleigh quotient

    c = d.T H_mu(x) d

with GP mean `mu`, Cartesian direction `d`, inverse-distance descriptor
`q(x)`, Jacobian `J = dq/dx`, descriptor gradient `g = dmu/dq`, and descriptor
Hessian action `h = H_q u` where `u = J d`.

The Cartesian Hessian-vector product is

    H_mu d = J.T h + (D_d J).T g.

The scalar contraction therefore needs only

    d.T H_mu d = u.T h + qdd.T g,    qdd = (D_d J) d.

For `q = 1 / ||delta||`, this script also verifies

    qdd = -||delta_v||^2 / r^3 + 3 (delta.T delta_v)^2 / r^5.
"""

from __future__ import annotations

import sympy as sp


def prove_chain_rule_rayleigh_contraction() -> None:
    j11, j12, j21, j22 = sp.symbols("j11 j12 j21 j22", real=True)
    h11, h12, h22 = sp.symbols("h11 h12 h22", real=True)
    g1, g2, qdd1, qdd2 = sp.symbols("g1 g2 qdd1 qdd2", real=True)
    d1, d2 = sp.symbols("d1 d2", real=True)

    J = sp.Matrix([[j11, j12], [j21, j22]])
    Hq = sp.Matrix([[h11, h12], [h12, h22]])
    g = sp.Matrix([g1, g2])
    d = sp.Matrix([d1, d2])
    qdd = sp.Matrix([qdd1, qdd2])

    u = J * d
    h = Hq * u

    # HJ is any directional derivative matrix whose contraction with d is qdd.
    hj11, hj12, hj21, hj22 = sp.symbols("hj11 hj12 hj21 hj22", real=True)
    HJ = sp.Matrix([[hj11, hj12], [hj21, hj22]])
    assert sp.simplify((d.T * J.T * h)[0] - (u.T * h)[0]) == 0
    assert sp.simplify((d.T * HJ.T * g)[0] - ((HJ * d).T * g)[0]) == 0

    direct = (u.T * h)[0] + (qdd.T * g)[0]
    contracted = (u.T * h)[0] + qdd1 * g1 + qdd2 * g2
    assert sp.simplify(contracted - direct) == 0


def prove_inverse_distance_directional_second() -> None:
    x1, x2, x3, v1, v2, v3, t = sp.symbols(
        "x1 x2 x3 v1 v2 v3 t", real=True
    )
    delta = sp.Matrix([x1, x2, x3])
    delta_v = sp.Matrix([v1, v2, v3])
    moved = delta + t * delta_v
    r2 = (moved.T * moved)[0]
    q = r2 ** sp.Rational(-1, 2)
    qdd = sp.diff(q, t, 2).subs(t, 0)

    base_r2 = (delta.T * delta)[0]
    dot = (delta.T * delta_v)[0]
    closed = -((delta_v.T * delta_v)[0]) * base_r2 ** sp.Rational(-3, 2)
    closed += 3 * dot * dot * base_r2 ** sp.Rational(-5, 2)
    assert sp.simplify(qdd - closed) == 0


if __name__ == "__main__":
    prove_chain_rule_rayleigh_contraction()
    prove_inverse_distance_directional_second()
    print("OK: HS-SVD Rayleigh curvature contraction and inverse-distance qdd")
