#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.12"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
#
# Hilbert-Schmidt SVD (HS-SVD) "stable basis" for the gradient-enhanced
# squared-exponential / Gaussian kernel -- the math foundation for the
# conditioning fix that makes the working interpolation matrix O(1)-conditioned
# INDEPENDENT of the nugget (the nugget only bounds cond at 1/eps ~ 1e4; the
# stable basis removes the ill-conditioning at the representation level instead).
#
# References (DOIs verified via ookcite):
#   Fasshauer & McCourt, "Stable Evaluation of Gaussian Radial Basis Function
#     Interpolants", SIAM J. Sci. Comput. 34(2):A737-A762, 2012.
#     doi:10.1137/110824784   (the HS-SVD, the Mercer eigenfunctions used here)
#   Fornberg, Larsson & Flyer, "Stable Computations with Gaussian Radial Basis
#     Functions", SIAM J. Sci. Comput. 33(2):869-892, 2011.
#     doi:10.1137/09076756X   (RBF-QR, the precursor stable-basis idea)
#   Fasshauer & McCourt, "Kernel-based Approximation Methods using MATLAB",
#     World Scientific, 2015.  doi:10.1142/9335   (book, Ch. on HS-SVD)
#   Fornberg, Lehto & Powell, "Stable calculation of Gaussian-based RBF-FD
#     stencils", Comput. Math. Appl. 65(4):627-637, 2013.
#     doi:10.1016/j.camwa.2012.11.006  (derivative/Hermite extension)
#
# This script DERIVES and SYMBOLICALLY VERIFIES (no finite differences):
#   1. the Mercer eigen-decomposition of the 1D Gaussian kernel:
#        K(x,z) = sum_n lambda_n phi_n(x) phi_n(z)
#      via the eigen-relation  int K(x,z) phi_n(z) rho(z) dz = lambda_n phi_n(x)
#      with the Gaussian weight rho and the Fasshauer-McCourt eigenfunctions.
#   2. the gradient eigenfunctions phi_n'(x) (Hermite recurrence), the
#      ingredient for the K_Eg / K_gg gradient blocks in the stable basis.
#
# The d-dimensional descriptor case (the inverse-distance feature space, n_pt
# pairtypes) is the tensor product of the 1D eigenfunctions; the gradient w.r.t.
# Cartesian coordinates composes the descriptor-space gradient with the
# inverse-distance Jacobi (already assembled in calculateGradientBetweenMoving-
# Atoms). The C++ port replaces the direct Phi*Lambda*Phi^T assembly + Cholesky
# with: build Phi (eigenfunctions at train pts) + the QR-based stable basis Psi,
# solve in Psi (well-conditioned), evaluate mean/grad/var from Psi.

import sympy as sp

x, z = sp.symbols("x z", real=True)
eps, alpha = sp.symbols("epsilon alpha", positive=True)  # shape, global scale

# Fasshauer-McCourt 2012 (doi:10.1137/110824784), eqs (3.x): for the Gaussian
# kernel K(x,z)=exp(-eps^2 (x-z)^2) under the weight
#   rho(x) = alpha/sqrt(pi) * exp(-alpha^2 x^2),
# define
beta = (1 + (2 * eps / alpha) ** 2) ** sp.Rational(1, 4)
delta2 = alpha**2 / 2 * (beta**2 - 1)            # delta^2
# eigenvalues: lambda_n = sqrt(alpha^2/(alpha^2+delta^2+eps^2))
#                          * (eps^2/(alpha^2+delta^2+eps^2))^n
denom = alpha**2 + delta2 + eps**2
lam = lambda n: sp.sqrt(alpha**2 / denom) * (eps**2 / denom) ** n
# eigenfunctions: phi_n(x) = gamma_n * exp(-delta^2 x^2) * H_n(alpha*beta*x)
gamma = lambda n: sp.sqrt(beta / (2**n * sp.factorial(n)))
phi = lambda n, t: gamma(n) * sp.exp(-delta2 * t**2) * sp.hermite(n, alpha * beta * t)

rho = alpha / sp.sqrt(sp.pi) * sp.exp(-(alpha**2) * z**2)
K = sp.exp(-(eps**2) * (x - z) ** 2)

print("=== Mercer eigen-relation check: int K(x,z) phi_n(z) rho(z) dz == lambda_n phi_n(x) ===")
ok_all = True
for n in range(3):
    lhs = sp.integrate(K * phi(n, z) * rho, (z, -sp.oo, sp.oo))
    rhs = lam(n) * phi(n, x)
    diff = sp.simplify(lhs - rhs)
    ok = diff == 0
    ok_all = ok_all and ok
    print(f"  n={n}: eigen-relation holds = {ok}")

# Gradient eigenfunctions: H_n'(u) = 2 n H_{n-1}(u), u = alpha*beta*x, so
#   phi_n'(x) = gamma_n exp(-delta^2 x^2) [ alpha*beta*2n H_{n-1}(u) - 2 delta^2 x H_n(u) ]
print("=== gradient eigenfunction phi_n'(x) (Hermite recurrence) check ===")
for n in range(3):
    u = alpha * beta * x
    analytic = gamma(n) * sp.exp(-delta2 * x**2) * (
        alpha * beta * 2 * n * sp.hermite(n - 1, u) if n > 0 else 0
    ) - gamma(n) * sp.exp(-delta2 * x**2) * 2 * delta2 * x * sp.hermite(n, u)
    direct = sp.diff(phi(n, x), x)
    ok = sp.simplify(direct - analytic) == 0
    ok_all = ok_all and ok
    print(f"  n={n}: phi_n'(x) recurrence holds = {ok}")

print(f"\nALL_CHECKS_PASS={ok_all}")
# eigenvalue decay (the source of the direct-basis ill-conditioning, and what
# the HS-SVD removes by working in Psi instead of K = Phi Lambda Phi^T):
print("eigenvalue ratio lambda_{n+1}/lambda_n =",
      sp.simplify(lam(1) / lam(0)), "(geometric, eps^2/denom < 1 -> Lambda spans many decades)")
