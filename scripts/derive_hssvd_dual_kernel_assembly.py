#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.12"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
"""Derive the exact HS-SVD dual training-kernel contraction.

Run with:
    uv run --script scripts/derive_hssvd_dual_kernel_assembly.py

The GP observes energies and Cartesian force components.  In the HS-SVD dual
path, positions are mapped to standardized inverse-distance descriptors q~ and
descriptor Jacobians J = dq~/dx.  For the SEXPAT squared-exponential kernel

    k(q, p) = magnSigma2 exp(-||q - p||^2),

the energy/force/force-force covariance blocks are directional derivatives of
k along the descriptor-Jacobian columns.  This script proves the formulas used
by assembleHssvdDualTrainingKernel, with the HS-SVD stable-basis reference DOI
validated in the gpr_optim_jcim OokCite collection:

    Fasshauer & McCourt, SIAM J. Sci. Comput. 2012, doi:10.1137/110824784.
"""

from __future__ import annotations

import sympy as sp


def check_zero(name: str, expr: sp.Expr) -> None:
    reduced = sp.factor(sp.simplify(expr))
    if reduced != 0:
        raise AssertionError(f"{name} did not simplify to zero: {reduced}")


def derive_vector_directional_blocks() -> None:
    """Check descriptor-direction formulas for two descriptor dimensions."""
    q0, q1, p0, p1 = sp.symbols("q0 q1 p0 p1", real=True)
    ai0, ai1, bj0, bj1 = sp.symbols("ai0 ai1 bj0 bj1", real=True)
    t, s, magn = sp.symbols("t s magnSigma2", positive=True)

    q = sp.Matrix([q0, q1])
    p = sp.Matrix([p0, p1])
    ai = sp.Matrix([ai0, ai1])
    bj = sp.Matrix([bj0, bj1])
    r = q - p

    def kernel(qv: sp.Matrix, pv: sp.Matrix) -> sp.Expr:
        d = qv - pv
        return magn * sp.exp(-(d.T * d)[0, 0])

    k = kernel(q, p)
    k_qdir = sp.diff(kernel(q + t * ai, p), t).subs(t, 0)
    k_pdir = sp.diff(kernel(q, p + s * bj), s).subs(s, 0)
    k_qpdir = (
        sp.diff(sp.diff(kernel(q + t * ai, p + s * bj), t), s)
        .subs({t: 0, s: 0})
    )

    check_zero("q_directional_derivative", k_qdir + 2 * k * (r.T * ai)[0, 0])
    check_zero("p_directional_derivative", k_pdir - 2 * k * (r.T * bj)[0, 0])
    check_zero(
        "mixed_directional_derivative",
        k_qpdir
        - 2 * k * (ai.T * bj)[0, 0]
        + 4 * k * (r.T * ai)[0, 0] * (r.T * bj)[0, 0],
    )


def derive_force_observation_signs() -> None:
    """Check the sign convention for stored Cartesian-gradient observations."""
    qi, qj, ji, jj, magn = sp.symbols("qi qj ji jj magnSigma2", real=True)
    xi, xj = sp.symbols("xi xj", real=True)
    q_of_xi = qi + ji * xi
    p_of_xj = qj + jj * xj
    k = magn * sp.exp(-(q_of_xi - p_of_xj) ** 2)
    base = k.subs({xi: 0, xj: 0})
    r = qi - qj

    d_xi = sp.diff(k, xi).subs({xi: 0, xj: 0})
    d_xj = sp.diff(k, xj).subs({xi: 0, xj: 0})
    d_xi_xj = sp.diff(sp.diff(k, xi), xj).subs({xi: 0, xj: 0})

    check_zero("energy_gradient_i_block", d_xi + 2 * base * r * ji)
    check_zero("energy_gradient_j_block", d_xj - 2 * base * r * jj)
    check_zero(
        "gradient_gradient_block",
        d_xi_xj - (2 * base * ji * jj - 4 * base * r**2 * ji * jj),
    )


def main() -> None:
    derive_vector_directional_blocks()
    derive_force_observation_signs()
    print("HSSVD_DUAL_KERNEL_ASSEMBLY_DERIVATION_PASS=True")


if __name__ == "__main__":
    main()
