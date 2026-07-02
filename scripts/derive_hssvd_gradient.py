#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.12", "numpy>=1.26"]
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

import sys

import numpy as np
import sympy as sp

sys.stdout.reconfigure(line_buffering=True)

x, z = sp.symbols("x z", real=True)
eps, alpha = sp.symbols("epsilon alpha", positive=True)  # shape, global scale

# Fasshauer-McCourt 2012 (doi:10.1137/110824784), eqs (3.x): for the Gaussian
# kernel K(x,z)=exp(-eps^2 (x-z)^2) under the weight
#   rho(x) = alpha/sqrt(pi) * exp(-alpha^2 x^2),
# define
beta = (1 + (2 * eps / alpha) ** 2) ** sp.Rational(1, 4)
delta2 = alpha**2 / 2 * (beta**2 - 1)  # delta^2
# eigenvalues: lambda_n = sqrt(alpha^2/(alpha^2+delta^2+eps^2))
#                          * (eps^2/(alpha^2+delta^2+eps^2))^n
denom = alpha**2 + delta2 + eps**2


def lam(n):
    return sp.sqrt(alpha**2 / denom) * (eps**2 / denom) ** n


# eigenfunctions: phi_n(x) = gamma_n * exp(-delta^2 x^2) * H_n(alpha*beta*x)
def gamma(n):
    return sp.sqrt(beta / (2**n * sp.factorial(n)))


def phi(n, t):
    return gamma(n) * sp.exp(-delta2 * t**2) * sp.hermite(n, alpha * beta * t)


rho = alpha / sp.sqrt(sp.pi) * sp.exp(-(alpha**2) * z**2)
K = sp.exp(-(eps**2) * (x - z) ** 2)

print(
    "=== Mercer eigen-relation check: int K(x,z) phi_n(z) rho(z) dz == lambda_n phi_n(x) ==="
)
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

# === Section 3: d-dimensional tensor-product Mercer relation (separability) ===
# The production kernel is separable over the d inverse-distance descriptors:
#   K_d(x,z) = prod_k exp(-eps^2 (x_k - z_k)^2).
# Its Mercer pair is the tensor product of the 1D pairs (Fasshauer-McCourt 2012,
# Sec. 5; book doi:10.1142/9335, Ch. 13):
#   Phi_alpha(x) = prod_k phi_{alpha_k}(x_k),  lambda_alpha = prod_k lambda_{alpha_k},
#   rho_d(x) = prod_k rho(x_k),  multi-index alpha = (alpha_1,..,alpha_d).
# The d-D eigen-relation factorises into d independent 1-D relations, so it holds
# whenever the 1-D one does. Verify explicitly in 2D for several multi-indices --
# this is what the C++ tensor-product eigenfunction assembly must reproduce.
print("\n=== 2D tensor-product Mercer relation (via separability) ===")
# K_2(x,z) = K(x1,z1) K(x2,z2), Phi_a(z)=phi_{a1}(z1) phi_{a2}(z2),
# rho_2(z)=rho(z1) rho(z2). The 2D integral FACTORISES into a product of two 1D
# Mercer integrals, so it need not be integrated in 2D:
#   int int K_2 Phi_a rho_2 dz1 dz2 = [int K(x1,z1)phi_{a1}rho dz1]
#                                     [int K(x2,z2)phi_{a2}rho dz2]
#                                   = lam_{a1}phi_{a1}(x1) . lam_{a2}phi_{a2}(x2)
#                                   = lam_a Phi_a(x).  (lam_a = prod lam_{a_k})
# We verify the factorisation by reusing the 1D integral I_n(x) directly.
x1, x2 = sp.symbols("x1 x2", real=True)
integrals = {}  # I_n(t) = int K(t,z) phi_n(z) rho dz, the verified integral
for n in range(3):
    integrals[n] = sp.integrate(K * phi(n, z) * rho, (z, -sp.oo, sp.oo))
for a in [(0, 0), (1, 0), (1, 1), (2, 1)]:
    lhs = integrals[a[0]].subs(x, x1) * integrals[a[1]].subs(x, x2)
    rhs = (lam(a[0]) * lam(a[1])) * (phi(a[0], x1) * phi(a[1], x2))
    ok = sp.simplify(lhs - rhs) == 0
    ok_all = ok_all and ok
    print(f"  alpha={a}: tensor eigen-relation holds = {ok}")


def Phi2(a, t1, t2):
    return phi(a[0], t1) * phi(a[1], t2)


# Multi-D gradient eigenfunction: by the product rule
#   d/dx_j Phi_alpha(x) = phi_{alpha_j}'(x_j) * prod_{k!=j} phi_{alpha_k}(x_k).
# Verify in 2D (the gradient-block design rows are these partials times sqrt(lam)).
print(
    "=== 2D gradient eigenfunction product rule "
    "d/dx1 Phi_a = phi'_{a1}(x1) phi_{a2}(x2) ==="
)
for a in [(1, 0), (2, 1), (3, 2)]:
    direct = sp.diff(Phi2(a, x1, x2), x1)
    analytic = sp.diff(phi(a[0], x1), x1) * phi(a[1], x2)
    ok = sp.simplify(direct - analytic) == 0
    ok_all = ok_all and ok
    print(f"  alpha={a}: d/dx1 product rule holds = {ok}")

# === Section 4: gradient eigen-relations (the K_Eg / K_gg block eigenstructure) ===
# Differentiating the 1-D Mercer relation in x:
#   int [d/dx K(x,z)] phi_n(z) rho(z) dz = lambda_n phi_n'(x),
# i.e. phi_n' are the eigenfunctions of the x-differentiated kernel with the SAME
# eigenvalues lambda_n. Hence the gradient blocks share the Mercer eigenstructure:
#   K_Eg(x,z) = d/dz K(x,z)      = sum_n lambda_n phi_n(x)  phi_n'(z),
#   K_gg(x,z) = d^2/dx dz K(x,z) = sum_n lambda_n phi_n'(x) phi_n'(z).
# So a gradient observation contributes the design row phi_n'(x) sqrt(lambda_n),
# stacked with the energy row phi_n(x) sqrt(lambda_n); the SAME thin-SVD stable
# basis then conditions the WHOLE gradient-enhanced system.
print(
    "=== gradient eigen-relation: "
    "int [d/dx K] phi_n(z) rho(z) dz == lam_n phi_n'(x) ==="
)
dxK = sp.diff(K, x)
for n in range(3):
    lhs = sp.integrate(dxK * phi(n, z) * rho, (z, -sp.oo, sp.oo))
    rhs = lam(n) * sp.diff(phi(n, x), x)
    ok = sp.simplify(lhs - rhs) == 0
    ok_all = ok_all and ok
    print(f"  n={n}: gradient eigen-relation holds = {ok}")

print(f"\nALL_SYMBOLIC_CHECKS_PASS={ok_all}")

# === Section 5: gradient-enhanced Gram identity  A_full A_full^T == K_full ===
# The decisive algorithm-level identity the C++ port implements. Stack, for the
# 1-D case (x scalar), the energy + gradient eigenfunction rows into
#   A_full = [ Phi ; Phi' ] diag(sqrt(lambda))  (truncated at N terms),
#   Phi[i,n]  = phi_n(x_i),   Phi'[i,n] = phi_n'(x_i).
# Then A_full A_full^T is the gradient-enhanced kernel matrix
#   [[ K_EE  K_Eg ],
#    [ K_gE  K_gg ]],   K_EE=K, K_Eg=d/dz K, K_gE=d/dx K, K_gg=d^2/dx dz K.
# Verified by truncated-series reconstruction against the CLOSED-FORM kernel
# derivatives (the Mercer series differentiates term-by-term; geometric lambda
# decay makes N terms converge). This is "symbolic eigenstructure + numeric
# series convergence", no finite differences.

EPS_V, ALPHA_V, NTERMS = 0.5, 1.0, 50
beta_v = (1.0 + (2.0 * EPS_V / ALPHA_V) ** 2) ** 0.25
delta2_v = ALPHA_V**2 / 2.0 * (beta_v**2 - 1.0)
denom_v = ALPHA_V**2 + delta2_v + EPS_V**2
lam_v = np.sqrt(ALPHA_V**2 / denom_v) * (EPS_V**2 / denom_v) ** np.arange(NTERMS)


def _hermite_phys(nmax, u):
    """Physicists' Hermite H_0..H_nmax and derivatives H' = 2n H_{n-1} at u."""
    H = np.zeros(nmax + 1)
    H[0] = 1.0
    if nmax >= 1:
        H[1] = 2.0 * u
    for n in range(1, nmax):
        H[n + 1] = 2.0 * u * H[n] - 2.0 * n * H[n - 1]
    dH = np.array([2.0 * n * H[n - 1] if n > 0 else 0.0 for n in range(nmax + 1)])
    return H, dH


def _phi_and_dphi(x):
    """phi_n(x) and phi_n'(x), n=0..NTERMS-1, with the float-domain gamma_n."""
    import math

    u = ALPHA_V * beta_v * x
    H, dH = _hermite_phys(NTERMS - 1, u)
    env = math.exp(-delta2_v * x * x)
    n = np.arange(NTERMS)
    # log-domain gamma_n = sqrt(beta/(2^n n!)); 2^n n! overflows int64 past n~20
    # (49! ~ 6e62), so use exp(0.5(log beta - n log2 - lgamma(n+1))).
    log_gam = 0.5 * (
        math.log(beta_v)
        - n * math.log(2.0)
        - np.array([math.lgamma(int(k) + 1) for k in n])
    )
    gam = np.exp(log_gam)
    phi_v = gam * env * H
    # phi' = gam*env*[ (alpha*beta) H'(u) - 2 delta2 x H(u) ]
    dphi_v = gam * env * (ALPHA_V * beta_v * dH - 2.0 * delta2_v * x * H)
    return phi_v, dphi_v


def _kernel_blocks(xi, xj):
    """Closed-form K, d/dz K, d/dx K, d^2/dx dz K at (x=xi, z=xj)."""
    d = xi - xj
    k = np.exp(-(EPS_V**2) * d * d)
    dzk = 2.0 * EPS_V**2 * d * k  # d/dz K
    dxk = -2.0 * EPS_V**2 * d * k  # d/dx K
    dxdzk = (2.0 * EPS_V**2 - 4.0 * EPS_V**4 * d * d) * k  # d^2/dx dz K
    return k, dzk, dxk, dxdzk


nodes = np.array([-1.3, -0.4, 0.2, 0.9, 1.7])
phis = [_phi_and_dphi(t) for t in nodes]
max_err = 0.0
for i, xi in enumerate(nodes):
    pi, dpi = phis[i]
    for j, xj in enumerate(nodes):
        pj, dpj = phis[j]
        ee = float(np.sum(lam_v * pi * pj))  # sum lam phi(xi) phi(xj)
        eg = float(np.sum(lam_v * pi * dpj))  # sum lam phi(xi) phi'(xj)
        ge = float(np.sum(lam_v * dpi * pj))  # sum lam phi'(xi) phi(xj)
        gg = float(np.sum(lam_v * dpi * dpj))  # sum lam phi'(xi) phi'(xj)
        k, dzk, dxk, dxdzk = _kernel_blocks(xi, xj)
        max_err = max(
            max_err, abs(ee - k), abs(eg - dzk), abs(ge - dxk), abs(gg - dxdzk)
        )
print(f"\n=== gradient-enhanced Gram reconstruction (N={NTERMS} terms) ===")
print(f"  max|A_full A_full^T - K_full| over EE/Eg/gE/gg blocks = {max_err:.3e}")
gram_ok = max_err < 1e-9
print(f"  GRADIENT_GRAM_RECONSTRUCTION_PASS={gram_ok}")

ok_all = ok_all and gram_ok
print(f"\nALL_CHECKS_PASS={ok_all}")
# eigenvalue decay (the source of the direct-basis ill-conditioning, and what
# the HS-SVD removes by working in Psi instead of K = Phi Lambda Phi^T):
print(
    "eigenvalue ratio lambda_{n+1}/lambda_n =",
    sp.simplify(lam(1) / lam(0)),
    "(geometric, eps^2/denom < 1 -> Lambda spans many decades)",
)
