#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy", "numpy"]
# ///
"""Two-scale (energy/gradient) noise for a derivative-enhanced GP.

Energy and gradient observations have different units. Separate observation
noise variances sigma2_E and sigma2_G can describe different measurement errors;
the number of rows alone does not determine either variance. Two facts:

  (1) The physical force is -grad(E_pred). Scaling energy and gradient targets
      separately is consistent when their observation operators and the full
      covariance are scaled too. Scaling only the targets changes the problem.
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

# ---- (1) target-only scaling changes the observation equations ----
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
print("  -> target-only scaling with unchanged observation operators is inconsistent")
print("  -> congruent scaling of targets, operators and covariance preserves the fit")
print("  -> separate physical noise variances instead change the statistical model")
