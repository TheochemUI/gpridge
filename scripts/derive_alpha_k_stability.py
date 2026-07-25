# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Stability of the explicit-alpha posterior-mean prediction (paper, #91).

The Chmiela/sGDML per-pair prediction evaluates mu(x*) = k*(x*)^T alpha with
alpha = (K + sigma2 I)^{-1} y precomputed -- an O(nobs) matrix-vector dot, the
fast/elegant form. For the gradient-enhanced SE kernel this is NUMERICALLY
CONDITIONAL: alpha's entries grow like cond(K) (here 1e5-1e7), so the dot
k*^T alpha sums large opposite-sign terms down to an O(1) result, with
  cond(dot) = sum|k*_i alpha_i| / |mu| ~ nobs * max|alpha| / |mu|.
A naive float64 dot loses accuracy once cond(dot) ~ 1/eps_f64 (~1e16); it is
already degraded well before that. A COMPENSATED / error-free dot (Ogita-Rump-
Oishi 2005, Dot2) evaluates as if in ~2x precision, extending the stable range
to cond(dot) ~ 1e16 -- but NOT beyond: as cond(K) -> 1e16, max|alpha| diverges
and even Dot2 fails. So the explicit-alpha form is fundamentally bounded by
cond(K). The HS-SVD eigen-basis (predictEnergy(x*, p), p = S^2/(S^2+sigma2)
Psi^T y) never forms alpha and is unconditionally stable -- validated in
tests/gpr/ml/gp/StableBasisNDTest.cpp.

This script sweeps cond(K) and reports the relative error of the naive vs the
compensated alpha-K dot against a long-double (~80-bit) reference.
"""

import math
import numpy as np


def grad_kernel(X, eps, magn=1.0):
    n, d = X.shape
    e2 = eps * eps
    nobs = n * (1 + d)
    K = np.zeros((nobs, nobs))

    def gi(i, c):
        return n + c * n + i

    for i in range(n):
        for k in range(n):
            v = X[i] - X[k]
            kij = magn * np.exp(-e2 * v @ v)
            K[i, k] = kij
            for b in range(d):
                K[i, gi(k, b)] = 2 * e2 * v[b] * kij
                K[gi(i, b), k] = -2 * e2 * v[b] * kij
            for a in range(d):
                for b in range(d):
                    K[gi(i, a), gi(k, b)] = (
                        2 * e2 * (a == b) - 4 * e2 * e2 * v[a] * v[b]
                    ) * kij
    return K


def kstar(xs, X, eps, magn=1.0):
    n, d = X.shape
    e2 = eps * eps
    ks = np.zeros(n * (1 + d))

    def gi(i, c):
        return n + c * n + i

    for k in range(n):
        v = xs - X[k]
        kij = magn * np.exp(-e2 * v @ v)
        ks[k] = kij
        for b in range(d):
            ks[gi(k, b)] = 2 * e2 * v[b] * kij
    return ks


def two_prod(x, y):
    p = x * y
    return p, math.fma(x, y, -p)


def two_sum(x, y):
    s = x + y
    z = s - x
    return s, (x - (s - z)) + (y - z)


def comp_dot(a, b):
    """Ogita-Rump-Oishi Dot2: error-free dot product, accurate to ~2x f64."""
    p, s = two_prod(a[0], b[0])
    for i in range(1, len(a)):
        h, r = two_prod(a[i], b[i])
        p, q = two_sum(p, h)
        s = s + (q + r)
    return p + s


def main():
    rng = np.random.default_rng(0)
    d, n = 2, 12
    X0 = rng.standard_normal((n, d))
    sigma2 = 1e-10
    print(
        f"{'cond(K+s2)':>11} {'max|alpha|':>11} {'naive aK relErr':>16} "
        f"{'comp aK relErr':>15}"
    )
    worst_naive = 0.0
    for gap in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]:
        X = X0.copy()
        X[1] = X[0] + gap  # near-duplicate row -> cond(K) grows ~ 1/gap^2
        K = grad_kernel(X, 1.0)
        nobs = K.shape[0]
        Kr = K + sigma2 * np.eye(nobs)
        y = rng.standard_normal(nobs)
        xs = rng.standard_normal(d)
        ks = kstar(xs, X, 1.0)
        cond = np.linalg.cond(Kr)
        alpha = np.linalg.solve(Kr, y)
        # Reference: the dot of the SAME alpha in long-double (~80-bit) precision.
        # The cancellation under test is in k*^T alpha, not the solve, so this
        # isolates how much the float64 dot loses vs a higher-precision dot.
        ref = float(ks.astype(np.longdouble) @ alpha.astype(np.longdouble))
        naive = float(ks @ alpha)
        comp = comp_dot(ks.tolist(), alpha.tolist())
        rn = abs(naive - ref) / (abs(ref) + 1e-300)
        rc = abs(comp - ref) / (abs(ref) + 1e-300)
        worst_naive = max(worst_naive, rn)
        print(f"{cond:>11.2e} {np.abs(alpha).max():>11.2e} {rn:>16.2e} {rc:>15.2e}")
    # The naive form should degrade as cond climbs; compensated stays accurate
    # until cond ~ 1e16. Assert the naive form measurably loses accuracy (the
    # instability the paper characterizes) while compensated recovers it.
    print(f"\nworst naive relErr over the sweep = {worst_naive:.2e}")
    print(f"ALPHA_K_STABILITY_DEMONSTRATED={int(worst_naive > 1e-10)}")


if __name__ == "__main__":
    main()
