#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.12"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
#
# Symbolic derivation for the affine-span HS-SVD representation used by
# StableBasisND::factorizeGPCartesianAffine.
#
# References (DOIs verified via ookcite):
#   Fasshauer & McCourt, "Stable Evaluation of Gaussian Radial Basis Function
#     Interpolants", SIAM J. Sci. Comput. 34(2):A737-A762, 2012.
#     doi:10.1137/110824784
#   Aurentz & Trefethen, "Chopping a Chebyshev Series",
#     ACM Trans. Math. Softw. 43(4), 2017. doi:10.1145/2998442
#
# Training descriptors z_i may lie in a low-dimensional affine span of the full
# descriptor space. Write a query descriptor as (u, n), with u in the affine
# span and n normal to it, while every training descriptor has normal coordinate
# zero. The full Gaussian kernel factorizes as
#
#   K((u,n), (v,0)) = exp(-||n||^2) exp(-||u-v||^2).
#
# Energy rows therefore need only the span Mercer basis, scaled by exp(-||n||^2).
# Force observations also differentiate in normal descriptor directions. The
# affine design preserves those blocks by appending first normal-derivative
# columns:
#
#   train energy:                 [ A(v),                    0 ]
#   train directional derivative: [ a A_v'(v), sqrt(2) b A(v) ]
#   query energy:        exp(-n^2)[ A(u),        sqrt(2) n A(u) ]
#
# for one span coordinate u, one normal coordinate n, tangent Jacobian component
# a, and normal Jacobian component b. The vector A is the span Mercer design row.
# The identities below are scalar dot-product identities; tensor products and
# multiple normal coordinates follow by summing the independent components.

import sys

import sympy as sp

sys.stdout.reconfigure(line_buffering=True)

u, v, ui, vj = sp.symbols("u v u_i v_j", real=True)
n, m, ni, mj = sp.symbols("n m n_i m_j", real=True)
a, b, ai, aj, bi, bj = sp.symbols("a b a_i a_j b_i b_j", real=True)

sqrt2 = sp.sqrt(2)
ku = sp.exp(-((u - v) ** 2))
scale = sp.exp(-(n**2))
K = sp.exp(-((u - v) ** 2) - (n - m) ** 2)


def holds(label: str, expr) -> bool:
    ok = sp.simplify(expr) == 0
    print(f"{label}: {ok}")
    if not ok:
        print(sp.simplify(expr))
    return ok


ok_all = True

print("=== affine Gaussian factorization ===")
ok_all &= holds(
    "query-to-training energy factorizes",
    K.subs(m, 0) - scale * ku,
)

print("\n=== query energy against training directional derivative ===")
direct_kstar = (a * sp.diff(K, v) + b * sp.diff(K, m)).subs(m, 0)
augmented_kstar = scale * (a * sp.diff(ku, v) + 2 * n * b * ku)
ok_all &= holds(
    "augmented query feature gives exact kstar", direct_kstar - augmented_kstar
)

direct_du = sp.diff(direct_kstar, u)
augmented_du = sp.diff(augmented_kstar, u)
ok_all &= holds("span-coordinate query gradient is exact", direct_du - augmented_du)

direct_dn = sp.diff(direct_kstar, n)
augmented_dn = (-2 * n * scale) * (a * sp.diff(ku, v)) + (
    sqrt2 * scale * (1 - 2 * n**2)
) * (sqrt2 * b * ku)
ok_all &= holds("normal-coordinate query gradient is exact", direct_dn - augmented_dn)

print("\n=== training derivative kernel block ===")
Kij = sp.exp(-((ui - vj) ** 2) - (ni - mj) ** 2)
kuij = sp.exp(-((ui - vj) ** 2))
direct_train = (
    ai * aj * sp.diff(Kij, ui, vj)
    + ai * bj * sp.diff(Kij, ui, mj)
    + bi * aj * sp.diff(Kij, ni, vj)
    + bi * bj * sp.diff(Kij, ni, mj)
).subs({ni: 0, mj: 0})
augmented_train = ai * aj * sp.diff(kuij, ui, vj) + 2 * bi * bj * kuij
ok_all &= holds(
    "tangent plus normal columns reproduce train derivative block",
    direct_train - augmented_train,
)

print("\n=== variance prior self-covariance ===")
augmented_self = scale**2 * (1 + 2 * n**2)
full_self = sp.Integer(1)
print(
    f"augmented feature self norm equals full prior: {sp.simplify(augmented_self - full_self) == 0}"
)
print(
    "variance rule: use k(x*,x*) = magnSigma2 and the exact augmented kstar; "
    "do not use the augmented feature row norm as the prior self-covariance."
)

print(f"\nAFFINE_HSSVD_DERIVATION_PASS={ok_all}")
sys.exit(0 if ok_all else 1)
