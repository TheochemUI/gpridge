"""Robust rows as a Student-t scale mixture, fitted by EM (SymPy check).

Model: each configuration i contributes a d-vector of targets y_i (energy
and 3N gradient channels). The observation model is

    y_i | f_i, lambda_i ~ N(f_i, Sigma / lambda_i),   lambda_i ~ Gamma(nu/2, nu/2)

so that marginally y_i - f_i ~ multivariate t_nu(0, Sigma) (Kuss 2006,
Tipping & Lawrence 2005). EM over lambda:

  E-step:  E[lambda_i | y_i] = (nu + d) / (nu + z_i^2),   z_i^2 = r_i^T Sigma^{-1} r_i
  M-step:  a Gaussian GP with per-configuration noise Sigma / w_i.

The residual r_i is the leave-one-geometry-out residual of the current GP,
and z_i^2 its squared Mahalanobis norm under the LOO predictive covariance.
The weight is one when z_i^2 equals its expectation d under the model.

This script verifies the E-step expectation and the M-step form.
"""

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import sympy as sp

nu, d, z2, lam = sp.symbols("nu d z2 lambda", positive=True)

# Gamma(nu/2, rate nu/2) prior times the Gaussian likelihood in lambda: the
# posterior is Gamma((nu + d)/2, rate (nu + z2)/2).
prior = lam ** (nu / 2 - 1) * sp.exp(-nu * lam / 2)
likelihood = lam ** (d / 2) * sp.exp(-lam * z2 / 2)
posterior_kernel = sp.simplify(prior * likelihood)
a = (nu + d) / 2
b = (nu + z2) / 2
gamma_kernel = lam ** (a - 1) * sp.exp(-b * lam)
assert sp.simplify(posterior_kernel / gamma_kernel) == 1
expectation = sp.integrate(lam * gamma_kernel, (lam, 0, sp.oo)) / sp.integrate(
    gamma_kernel, (lam, 0, sp.oo)
)
weight = sp.simplify(expectation)
assert sp.simplify(weight - (nu + d) / (nu + z2)) == 0
print("E-step weight w = E[lambda | y] =", weight)
# Unit weight at the model's own expectation z2 = d, decreasing in z2.
assert sp.simplify(weight.subs(z2, d)) == 1
assert (
    sp.simplify(sp.diff(weight, z2)) < 0
    if False
    else sp.simplify(sp.diff(weight, z2) * (nu + z2) ** 2) == -(nu + d)
)
# Extra noise the Gaussian machinery adds on top of the base noise sigma2:
sigma2 = sp.symbols("sigma2", positive=True)
extra = sp.simplify(sigma2 / weight - sigma2)
assert sp.simplify(extra - sigma2 * (z2 - d) / (nu + d)) == 0
print(
    "M-step extra noise per channel of row i: sigma2 * (z2 - d) / (nu + d), floored at 0"
)
# Gaussian limit: nu -> infinity gives weight 1 for every row.
assert sp.limit(weight, nu, sp.oo) == 1
print("nu -> oo recovers the Gaussian likelihood")
