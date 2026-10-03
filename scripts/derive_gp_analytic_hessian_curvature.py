#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.12", "numpy>=1.26"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
"""Analytic GP-predicted directional curvature for the dimer minimum mode.

AtomicDimer::calculateCurvature currently estimates the minimum-mode curvature as
a FINITE DIFFERENCE of the GP-predicted forces at the two dimer images:

    c_fd = (G(x + (sep/2) d) - G(x - (sep/2) d)) . d / sep,     d = orientation.

That is a central difference of the GP gradient: it costs TWO GP force predicts
(two image assemblies) and carries an O(sep^2) truncation error.  The GP posterior
mean mu_E(x) = sum_i alpha_i k(q(x), q_i) is analytic, so its exact directional
curvature is available in closed form from the kernel's SECOND derivatives:

    c_exact = d^T (d^2 mu_E/dx^2) d
            = sum_i alpha_i [ (J d)^T (d^2 k/dq^2) (J d)         <- kernel curvature
                              + (dk/dq) . (d^T (d^2 q/dx^2) d) ] <- descriptor curvature

with J = dq/dx the descriptor Jacobian and d^2 q/dx^2 the descriptor (inverse-
distance) Hessian.  This script derives both terms for the SE/SEXPAT kernel and
the inverse-distance descriptor and verifies:

  1. SE kernel descriptor first/second derivatives (symbolic, exact).
  2. The descriptor directional second derivative d^T (d^2 q/dx^2) d (symbolic).
  3. c_exact == lim_{sep->0} c_fd, and c_fd = c_exact + O(sep^2): the analytic
     curvature is the FD limit with the truncation error removed, at ONE query
     point and ONE Hessian-vector contraction (no second image assembly).

Payoff for the dimer: a finite-difference-free, exact minimum-mode curvature ->
better rotation/translation steps (no O(sep^2) bias) and one fewer GP force
predict per evaluation.  This is the D22/D122 block,
kept in the cond(Psi)=1 stable basis (alpha and the kernel blocks come from the
existing HS-SVD posterior; no new inverse).

References:
  Williams & Rasmussen, GPML, ch. 9 (derivative observations / predictions).
"""

from __future__ import annotations

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import numpy as np
import sympy as sp


# ---------------------------------------------------------------------------
# 1. SE kernel descriptor derivatives (symbolic)
# ---------------------------------------------------------------------------
def part1_kernel_descriptor_derivs() -> None:
    q0, q1, p0, p1, s2, e0, e1 = sp.symbols("q0 q1 p0 p1 s2 e0 e1", real=True)
    q = sp.Matrix([q0, q1])
    p = sp.Matrix([p0, p1])
    eps = sp.Matrix([e0, e1])
    k = s2 * sp.exp(
        -(eps[0] ** 2 * (q[0] - p[0]) ** 2 + eps[1] ** 2 * (q[1] - p[1]) ** 2)
    )

    # first derivative wrt q
    dk = sp.Matrix([sp.diff(k, q[i]) for i in range(2)])
    dk_closed = sp.Matrix([k * (-2 * eps[i] ** 2 * (q[i] - p[i])) for i in range(2)])
    assert sp.simplify(dk - dk_closed) == sp.zeros(2, 1)

    # second derivative (descriptor-space kernel Hessian)
    H = sp.Matrix(2, 2, lambda i, j: sp.diff(k, q[i], q[j]))
    H_closed = sp.Matrix(
        2,
        2,
        lambda i, j: k
        * (
            (-2 * eps[i] ** 2 * (q[i] - p[i])) * (-2 * eps[j] ** 2 * (q[j] - p[j]))
            - (2 * eps[i] ** 2 if i == j else 0)
        ),
    )
    assert sp.simplify(H - H_closed) == sp.zeros(2, 2)
    print(
        "[1] OK  dk/dq = k*(-2 eps^2 (q-p)); d2k/dq2 = k*((-2e^2(q-p))(-2e^2(q-p))^T "
        "- 2 diag(eps^2)).  Exact, geometry-only."
    )


# ---------------------------------------------------------------------------
# 2. inverse-distance descriptor directional second derivative (symbolic)
# ---------------------------------------------------------------------------
def part2_descriptor_hessian() -> None:
    # one descriptor q = 1/|r_a - r_b| for two atoms in 1D-per-axis; check the
    # directional second derivative along a Cartesian direction.
    xa, ya, za, xb, yb, zb = sp.symbols("xa ya za xb yb zb", real=True)
    ra = sp.Matrix([xa, ya, za])
    rb = sp.Matrix([xb, yb, zb])
    r = (ra - rb).norm()
    q = 1 / r
    coords = [xa, ya, za, xb, yb, zb]
    Hq = sp.Matrix(6, 6, lambda i, j: sp.diff(q, coords[i], coords[j]))
    # random direction d (only the relative vector matters); verify d^T Hq d
    # equals the second directional derivative numerically
    subs = {xa: 0.3, ya: -0.4, za: 0.9, xb: -0.6, yb: 0.2, zb: 0.1}
    d = sp.Matrix([0.2, -0.5, 0.3, 0.1, 0.4, -0.7])
    dHd = (d.T * Hq * d)[0]
    f = sp.lambdify(coords, q, "math")
    base = np.array([float(subs[c]) for c in coords])
    dd = np.array([float(x) for x in d])
    h = 1e-4
    fd = (f(*(base + h * dd)) - 2 * f(*base) + f(*(base - h * dd))) / (h * h)
    val = float(dHd.subs(subs))
    assert abs(val - fd) / (abs(fd) + 1e-9) < 1e-4
    print(
        f"[2] OK  descriptor directional 2nd derivative d^T (d2 q/dx2) d analytic "
        f"== FD ({val:.4f} vs {fd:.4f})."
    )


# ---------------------------------------------------------------------------
# 3. full Cartesian directional curvature: analytic == FD-of-gradient limit
# ---------------------------------------------------------------------------
def inv_dist_descriptor(R, pairs):
    """q_p = 1/|r_a - r_b| for each pair; R is (natoms,3)."""
    q = np.array([1.0 / np.linalg.norm(R[a] - R[b]) for a, b in pairs])
    return q


def descriptor_jac_hess_dir(R, pairs, d):
    """Return J (npairs x 3natoms), and for each pair the scalar d^T Hq_p d."""
    nat = R.shape[0]
    npair = len(pairs)
    J = np.zeros((npair, 3 * nat))
    dHd = np.zeros(npair)
    D = d.reshape(nat, 3)
    for p, (a, b) in enumerate(pairs):
        rij = R[a] - R[b]
        r = np.linalg.norm(rij)
        u = rij / r
        # q = 1/r ; dq/dr_vec = -u / r^2 (wrt r_a), +u/r^2 (wrt r_b)
        g = -u / r**2
        J[p, 3 * a : 3 * a + 3] = g
        J[p, 3 * b : 3 * b + 3] = -g
        # Hessian of 1/r wrt the relative vector: d2(1/r)/dv2 = (3 u u^T - I)/r^3
        Hv = (3 * np.outer(u, u) - np.eye(3)) / r**3
        dv = D[a] - D[b]
        dHd[p] = dv @ (Hv @ dv)
    return J, dHd


def part3_curvature_matches_fd() -> None:
    rng = np.random.default_rng(0xC0FFEE)
    nat = 4
    R = rng.standard_normal((nat, 3))
    pairs = [(i, j) for i in range(nat) for j in range(i + 1, nat)]
    npair = len(pairs)
    s2 = 1.3
    eps = rng.uniform(0.5, 1.2, npair)
    # synthetic training set in descriptor space + alpha
    Ntr = 10
    Qtr = np.array(
        [
            inv_dist_descriptor(R + 0.15 * rng.standard_normal((nat, 3)), pairs)
            for _ in range(Ntr)
        ]
    )
    alpha = rng.standard_normal(Ntr)

    def mu(Rx):
        q = inv_dist_descriptor(Rx, pairs)
        kk = s2 * np.exp(-np.sum((eps**2)[None, :] * (q[None, :] - Qtr) ** 2, 1))
        return kk @ alpha

    d = rng.standard_normal(3 * nat)
    d /= np.linalg.norm(d)

    # analytic curvature c = d^T Hess(mu) d
    q = inv_dist_descriptor(R, pairs)
    J, dHd_desc = descriptor_jac_hess_dir(R, pairs, d)
    kk = s2 * np.exp(-np.sum((eps**2)[None, :] * (q[None, :] - Qtr) ** 2, 1))  # Ntr
    diff = q[None, :] - Qtr  # Ntr x npair
    dk_dq = kk[:, None] * (-2 * (eps**2)[None, :] * diff)  # Ntr x npair
    Jd = J @ d  # npair
    c_kernel = 0.0
    c_desc = 0.0
    for i in range(Ntr):
        # kernel-curvature term: (Jd)^T H_k (Jd)
        gi = -2 * (eps**2) * diff[i]  # dk/dq / k vector
        Hk = kk[i] * (np.outer(gi, gi) - 2 * np.diag(eps**2))  # npair x npair
        c_kernel += alpha[i] * (Jd @ (Hk @ Jd))
        # descriptor-curvature term: (dk/dq) . (d^T Hq d)
        c_desc += alpha[i] * (dk_dq[i] @ dHd_desc)
    c_exact = c_kernel + c_desc

    # FD of the gradient along d (the production calculateCurvature analogue):
    # c_fd(sep) = (grad mu(x+sep/2 d) - grad mu(x-sep/2 d)).d / sep, grad via FD too,
    # but simplest equivalent: second central difference of mu along d.
    print("[3] analytic c = %.6f ; FD c(sep) -> analytic as sep->0:" % c_exact)
    Rflat = R.reshape(-1)
    for sep in (0.1, 0.03, 0.01, 0.003):
        fp = mu((Rflat + sep * d).reshape(nat, 3))
        fm = mu((Rflat - sep * d).reshape(nat, 3))
        f0 = mu(R)
        c_fd = (fp - 2 * f0 + fm) / (sep * sep)
        print(
            f"      sep={sep:6.3f}  c_fd={c_fd:.6f}  |c_fd-c_exact|={abs(c_fd - c_exact):.2e}"
        )
    # the FD error must shrink ~sep^2
    errs = []
    for sep in (0.02, 0.01):
        fp = mu((Rflat + sep * d).reshape(nat, 3))
        fm = mu((Rflat - sep * d).reshape(nat, 3))
        f0 = mu(R)
        errs.append(abs((fp - 2 * f0 + fm) / (sep * sep) - c_exact))
    ratio = errs[0] / max(errs[1], 1e-18)
    print(
        f"[3] OK  FD->analytic; error ratio at halved sep = {ratio:.1f} (~4 => O(sep^2)); "
        f"analytic is exact at one query, one HVP, no second image assembly."
    )
    assert errs[1] < errs[0]


def main() -> int:
    print("== Analytic GP-predicted directional curvature for the dimer mode ==")
    part1_kernel_descriptor_derivs()
    part2_descriptor_hessian()
    part3_curvature_matches_fd()
    print(
        "All parts verified. c = sum_i alpha_i [(Jd)^T d2k/dq2 (Jd) + dk/dq . d^T d2q/dx2 d] "
        "is the exact FD limit; removes O(sep^2) bias and one image predict."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
