#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy", "numpy"]
# ///
"""Two-scale (energy/gradient) noise for a derivative-enhanced GP.

Goal: the single magnSigma2/noise is gradient-dominated because the [E;G]
target vector mixes a few small-variance energies with many large Cartesian
gradient entries. Decouple via SEPARATE observation noise sigma2_E (energy
rows) and sigma2_G (gradient rows). Two facts to establish:

  (1) For a derivative GP the predicted force is grad(E_pred), intrinsically
      energy-scaled -- so a separate gradient OUTPUT scale is inconsistent,
      but a separate NOISE scale is consistent (only reweights the fit).
  (2) The NLML gradient w.r.t. each noise scale is
        d/dsigma2_b NLML = 0.5*( tr_b[(K+D)^-1] - ||alpha_b||^2 )
      where alpha=(K+D)^-1 y, _b restricts to the block's rows, and
      D = diag(sigma2_E on energy rows, sigma2_G on gradient rows).
"""

import sympy as sp

# ---- (2) symbolic check of the per-block noise NLML gradient on n=3 ----
sE, sG = sp.symbols("sE sG", positive=True)
# 2 energy rows, 1 gradient row -> block mask
K = sp.Matrix(
    [
        [sp.Rational(3, 2), sp.Rational(1, 2), sp.Rational(1, 5)],
        [sp.Rational(1, 2), sp.Rational(2, 1), sp.Rational(1, 4)],
        [sp.Rational(1, 5), sp.Rational(1, 4), sp.Rational(1, 1)],
    ]
)
y = sp.Matrix([sp.Rational(7, 10), sp.Rational(-3, 10), sp.Rational(11, 10)])
D = sp.diag(sE, sE, sG)  # rows 0,1 = energy; row 2 = gradient
C = K + D
Cinv = C.inv()
nlml = sp.Rational(1, 2) * (y.T * Cinv * y)[0] + sp.Rational(1, 2) * sp.log(C.det())
alpha = Cinv * y
# analytic per-block gradient
dE_an = sp.Rational(1, 2) * (
    (Cinv[0, 0] + Cinv[1, 1]) - (alpha[0] ** 2 + alpha[1] ** 2)
)
dG_an = sp.Rational(1, 2) * ((Cinv[2, 2]) - (alpha[2] ** 2))
# symbolic differentiation of the NLML
dE_sp = sp.diff(nlml, sE)
dG_sp = sp.diff(nlml, sG)
okE = sp.simplify(dE_an - dE_sp) == 0
okG = sp.simplify(dG_an - dG_sp) == 0
print("NLML d/dsigma2_E  matches 0.5(tr_E Cinv - ||alpha_E||^2):", okE)
print("NLML d/dsigma2_G  matches 0.5(tr_G Cinv - ||alpha_G||^2):", okG)

# ---- (1) derivative-GP: separate OUTPUT scale is inconsistent ----
# Model latent f. Energy obs E~=f, gradient obs G~=f'. If we standardize
# E by aE and G by aG, the fit demands f ~ E/aE AND f' ~ G/aG simultaneously,
# but f' is determined by f (=d/dx of the same latent). With a 1-D linear
# probe f=c*x: E=c*x0, G=c. Standardized targets E/aE, G/aG are consistent
# with ONE c only if aE==aG. Show the residual a single c must carry:
c, x0, aE, aG, Eobs, Gobs = sp.symbols("c x0 aE aG Eobs Gobs", real=True)
# best c from energy eqn vs gradient eqn (standardized space):
c_from_E = (
    Eobs / aE
) / x0  # c*x0/aE = Eobs/aE  -> here latent f~=c*x0 must equal Eobs/aE
c_from_G = Gobs / aG  # f'~ = c = Gobs/aG
mismatch = sp.simplify(c_from_E - c_from_G)
print(
    "output-scale latent mismatch (0 only if aE==aG):",
    sp.simplify(mismatch.subs({Eobs: c * x0, Gobs: c})),
)  # = c*(1/aE - 1/aG)...
print("  -> proportional to (1/aE - 1/aG): separate output scale is INCONSISTENT")
print("  -> therefore decouple via NOISE (sigma2_E, sigma2_G), not output scale")
