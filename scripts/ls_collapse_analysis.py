#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy"]
# ///
"""Why the SExpAt length scale collapses in the derivative GP, and the
statistical consistency condition that prevents it.

Model (1-D probe, SE kernel): k(x,x') = s2 * exp(-(x-x')^2/(2 l^2)).
Energy obs y_E = f(x_i); gradient obs y_G = f'(x_i). Derivative-GP blocks:
  K_EE = k                              ~ s2
  K_EG = d/dx' k = (x-x')/l^2 * k       ~ s2/l
  K_GG = d2/dxdx' k = (1/l^2 - (x-x')^2/l^4) k   ~ s2/l^2   (diag -> s2/l^2)
So the gradient-observation prior variance is s2/l^2. CONSISTENCY: the GP can
only be calibrated to BOTH the energy spread (var y_E) and the force spread
(var y_G) if  s2 = var(y_E)  AND  s2/l^2 = var(y_G), i.e.
            l* = sqrt(var(y_E)/var(y_G)) = sigma_E / sigma_G.
If the SCG fits s2 to the energies but lets l float, the IMPLIED force variance
s2/l^2 != var(y_G); the NLML can lower the gradient mahalanobis term by shrinking
l (raising s2/l^2 toward the large force residuals), collapsing l and blowing up
the predicted force ~ s2/l^2.
"""

import numpy as np

rng = np.random.default_rng(0)
# Build a small 1-D derivative-GP problem with a SMALL energy spread and a
# LARGE force spread (the gradient-dominated regime of 12/16/18).
N = 6
x = np.linspace(0.0, 1.0, N)
sigE, sigG = 0.3, 8.0  # energy std vs force RMS (force >> energy)
yE = sigE * rng.standard_normal(N)
yG = sigG * rng.standard_normal(N)
y = np.concatenate([yE, yG])
noise = 1e-4


def K(s2, lengthscale):
    dx = x[:, None] - x[None, :]
    kee = s2 * np.exp(-(dx**2) / (2 * lengthscale**2))
    keg = (dx / lengthscale**2) * kee  # d/dx' : energy-row, gradient-col
    kge = -keg.T
    kgg = (1.0 / lengthscale**2 - dx**2 / lengthscale**4) * kee
    M = np.block([[kee, keg], [kge, kgg]]) + noise * np.eye(2 * N)
    return M


def nlml(s2, lengthscale):
    M = K(s2, lengthscale)
    try:
        Lc = np.linalg.cholesky(M)
    except np.linalg.LinAlgError:
        return np.inf
    a = np.linalg.solve(M, y)
    return 0.5 * y @ a + np.sum(np.log(np.diag(Lc)))


# 1) profile NLML over l at s2 = var(yE) (the energy-anchored magn): does l collapse?
s2E = np.var(yE)
ls = np.geomspace(1e-3, 3.0, 40)
vals = [nlml(s2E, lengthscale) for lengthscale in ls]
i = int(np.nanargmin(vals))
print(
    f"s2=var(yE)={s2E:.4f}: NLML-min at l={ls[i]:.4g} (grid min {ls[0]:.0e}); "
    f"collapse={'YES' if i <= 1 else 'no'}"
)
print(f"  consistency l* = sigma_E/sigma_G = {sigE / sigG:.4g}")

# 2) profile jointly over (s2,l): where is the global optimum?
S = np.geomspace(1e-3, 100, 40)
best = (np.inf, 0, 0)
for s2 in S:
    for lengthscale in ls:
        v = nlml(s2, lengthscale)
        if v < best[0]:
            best = (v, s2, lengthscale)
print(
    f"joint optimum: s2={best[1]:.4g} l={best[2]:.4g}  "
    f"implied force-var s2/l^2={best[1] / best[2] ** 2:.4g} vs var(yG)={np.var(yG):.4g}"
)

# 3) the fix: constrain s2/l^2 = var(yG) AND s2 = var(yE) -> l = sigma_E/sigma_G
l_consistent = np.sqrt(np.var(yE) / np.var(yG))
print(
    f"consistent (s2=var yE, l=sqrt(varE/varG)): l={l_consistent:.4g}, "
    f"force-var s2/l^2={s2E / l_consistent**2:.4g} (==var yG by construction)"
)
