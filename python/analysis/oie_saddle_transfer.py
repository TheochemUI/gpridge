"""Saddle-curvature transfer factor of the derivative-observation GP.

Model problem: true PES f(x) = -a x^2/2 (saddle at 0), RBF kernel with
lengthscale l, two observations at +-d carrying values and gradients,
i.i.d. noise s2 on both channels. The transfer factor

    T(u = d/l, s2) = m''(0) / f''(0)

measures how faithfully the GP mean reproduces the true saddle
curvature that the dimer rotation and the NEB climbing image consume.

Verified table (mpmath, 50 digits):

    u=d/l   s2<=1e-4   s2=1e-2
    0.05      1.0025     0.50   <- noise floor halves the curvature
    0.25      1.064
    0.5       1.265
    1.0       2.024      <- GP reports DOUBLE the true curvature
    2.0       0.547      <- and roughly half at two lengthscales

Consequences for the OIE loop:
  * Gradient observations are what make tight spacing faithful: the
    value-only GP has T(1) = 0 exactly and T < 0 below one lengthscale
    (no curvature information in values closer than l).
  * At chain-spacing ~ l the surrogate's mode magnitudes are ~2x; any
    certificate consuming GP curvature near that regime inherits the
    bias.
  * The noise floor sets a resolution limit: observations closer than
    d_min(s2, l, |f''|) stop adding curvature information, which is the
    quantitative grounding for EMD-near admission thresholds.

Run: python oie_saddle_transfer.py  (needs mpmath)
"""

import mpmath as mp

mp.mp.dps = 50


def transfer(u, s2, ell=1, a=1):
    ell = mp.mpf(ell)
    d = mp.mpf(u) * ell
    a = mp.mpf(a)

    def k00(p, q):
        return mp.e ** (-((p - q) ** 2) / (2 * ell**2))

    def k01(p, q):
        return ((p - q) / ell**2) * k00(p, q)

    def k11(p, q):
        return (1 / ell**2 - (p - q) ** 2 / ell**4) * k00(p, q)

    pts = [d, -d]
    n = 2
    K = mp.matrix(2 * n, 2 * n)
    for i, pi in enumerate(pts):
        for j, pj in enumerate(pts):
            K[i, j] = k00(pi, pj)
            K[i, n + j] = k01(pi, pj)
            K[n + i, j] = k01(pj, pi)
            K[n + i, n + j] = k11(pi, pj)
    for i in range(2 * n):
        K[i, i] += s2
    y = mp.matrix([-a * d**2 / 2, -a * d**2 / 2, -a * d, a * d])
    alpha = mp.lu_solve(K, y)

    def d2k00(p):
        return (-(1 / ell**2) + p**2 / ell**4) * mp.e ** (-(p**2) / (2 * ell**2))

    def d2k01(p):
        return (3 * p / ell**4 - p**3 / ell**6) * mp.e ** (
            -(p**2) / (2 * ell**2)
        )

    c = sum(alpha[j] * d2k00(pts[j]) for j in range(n)) + sum(
        alpha[n + j] * d2k01(pts[j]) for j in range(n)
    )
    return c / (-a)


if __name__ == "__main__":
    print(
        f"{'u=d/l':>7} {'s2=1e-8':>12} {'s2=1e-6':>12} {'s2=1e-4':>12} {'s2=1e-2':>12}"
    )
    for u in (0.05, 0.1, 0.25, 0.5, 1.0, 2.0):
        row = [transfer(u, mp.mpf(s)) for s in ("1e-8", "1e-6", "1e-4", "1e-2")]
        print(f"{u:>7} " + " ".join(f"{mp.nstr(v, 6):>12}" for v in row))
