#!/usr/bin/env python3
"""Symbolic derivation + verification of the eigenfunction / eigenvalue
HYPERPARAMETER derivatives d/d(eps) for the HS-SVD Gaussian Mercer basis.

This is the analytic piece the tensor-dA (O(npr)) block-LOO gradient needs:
dK = (dA) A^T + A (dA)^T with A = Phi diag(sqrt(lambda)), so we need
  dPhi/deps  and  d sqrt(lambda_n)/deps,
matching StableBasis1D::factorize / ::eigenfunctions exactly:

  beta   = (1 + (2 eps/alpha)^2)^(1/4)
  delta2 = alpha^2/2 (beta^2 - 1)
  denom  = alpha^2 + delta2 + eps^2
  lam_n  = sqrt(alpha^2/denom) * (eps^2/denom)^n         (sqrt_lam_n = sqrt(lam_n))
  phi_n(x) = sqrt(beta/(2^n n!)) exp(-delta2 x^2) H_n(alpha beta x)

The C++ evaluates phi_n via the normalized recurrence
  psi_0=sqrt(beta), psi_1=sqrt(2 beta) u, u=alpha beta x,
  psi_{n+1}=sqrt(2/(n+1)) u psi_n - sqrt(n/(n+1)) psi_{n-1}, phi_n = exp(-delta2 x^2) psi_n.
We verify the d/deps of that recurrence matches sympy's exact d/deps.
"""
import sympy as sp

eps, alpha, x = sp.symbols("epsilon alpha x", positive=True)

beta = (1 + (2 * eps / alpha) ** 2) ** sp.Rational(1, 4)
delta2 = alpha**2 / 2 * (beta**2 - 1)
denom = alpha**2 + delta2 + eps**2

# --- closed forms to implement (verify against sympy diff) ---
dbeta = sp.diff(beta, eps)
dbeta_claim = 2 * eps / (alpha**2 * beta**3)
print("dbeta/deps matches 2 eps/(alpha^2 beta^3):",
      sp.simplify(dbeta - dbeta_claim) == 0)

ddelta2 = sp.diff(delta2, eps)
ddelta2_claim = alpha**2 * beta * dbeta_claim
print("ddelta2/deps matches alpha^2 beta dbeta:",
      sp.simplify(ddelta2 - ddelta2_claim) == 0)

ddenom = sp.diff(denom, eps)
print("ddenom/deps matches ddelta2 + 2 eps:",
      sp.simplify(ddenom - (ddelta2_claim + 2 * eps)) == 0)

# sqrt_lam_n = sqrt(lam0) r^(n/2), lam0 = sqrt(alpha^2/denom), r = eps^2/denom
n = sp.symbols("n", nonnegative=True, integer=True)
lam0 = sp.sqrt(alpha**2 / denom)
r = eps**2 / denom
sqrt_lam = sp.sqrt(lam0) * r ** (sp.Rational(1, 2) * n)
dsqrt_lam = sp.diff(sqrt_lam, eps)
# implementable form: sqrt_lam * [ (1/(2 lam0)) dlam0 + (n/(2 r)) dr ]
dlam0 = sp.diff(lam0, eps)
dr = sp.diff(r, eps)
dsqrt_lam_claim = sqrt_lam * (dlam0 / (2 * lam0) + n * dr / (2 * r))
print("d sqrt_lam_n/deps matches sqrt_lam*[dlam0/(2lam0)+ n dr/(2r)]:",
      sp.simplify(dsqrt_lam - dsqrt_lam_claim) == 0)

# --- dphi_n/deps via the normalized recurrence d/deps, vs sympy exact ---
def gamma(k):
    return sp.sqrt(beta / (2**k * sp.factorial(k)))

def phi(k):
    return gamma(k) * sp.exp(-delta2 * x**2) * sp.hermite(k, alpha * beta * x)

u = alpha * beta * x
env = sp.exp(-delta2 * x**2)
du = sp.diff(u, eps)
denv = sp.diff(env, eps)

# normalized psi recurrence and its eps-derivative, carried in parallel
psi = [sp.sqrt(beta), sp.sqrt(2 * beta) * u]
dpsi = [sp.diff(psi[0], eps), sp.diff(psi[1], eps)]
NMAX = 5
for k in range(1, NMAX):
    a = sp.sqrt(sp.Rational(2, k + 1))
    b = sp.sqrt(sp.Rational(k, k + 1))
    psi.append(a * u * psi[k] - b * psi[k - 1])
    # d/deps of the recurrence: only u and the psi's depend on eps (a,b const)
    dpsi.append(a * (du * psi[k] + u * dpsi[k]) - b * dpsi[k - 1])

ok = True
for k in range(NMAX):
    phi_k = env * psi[k]
    dphi_k_recur = denv * psi[k] + env * dpsi[k]
    dphi_k_exact = sp.diff(phi(k), eps)
    match = sp.simplify(dphi_k_recur - dphi_k_exact) == 0
    ok = ok and match
    print(f"  dphi_{k}/deps recurrence == exact:", match)
print("ALL dphi/deps recurrence matches exact:", ok)

# --- force-row eps-derivative: d/deps of phi_n'(x) (the spatial gradient) ---
# eigen1dSecond computes phi_n'(x) = env (alpha*beta*sqrt(2n) psi_{n-1} - 2 delta2 x psi_n).
# We need d/deps of that for the gradient-enhanced (force) design rows.
print("\n=== force-row d/deps verification ===")
dphidx = [sp.diff(phi(k), x) for k in range(NMAX)]
# parallel recurrence form: reuse psi, dpsi (eps-derivs) already built above
ok2 = True
for k in range(NMAX):
    # analytic via the deriv formula + product/chain rule
    # phi_k' = env*(alpha*beta*sqrt(2k) psi_{k-1} - 2 delta2 x psi_k)
    psi_km1 = psi[k - 1] if k >= 1 else sp.Integer(0)
    dpsi_km1 = dpsi[k - 1] if k >= 1 else sp.Integer(0)
    sqrt2k = sp.sqrt(2 * k)
    inner = alpha * beta * sqrt2k * psi_km1 - 2 * delta2 * x * psi[k]
    dinner = (alpha * (sp.diff(beta, eps) * sqrt2k * psi_km1
                       + beta * sqrt2k * dpsi_km1)
              - 2 * x * (sp.diff(delta2, eps) * psi[k] + delta2 * dpsi[k]))
    dphidx_recur = denv * inner + env * dinner
    dphidx_exact = sp.diff(dphidx[k], eps)
    match = sp.simplify(dphidx_recur - dphidx_exact) == 0
    ok2 = ok2 and match
    print(f"  d(phi_{k}')/deps recurrence == exact:", match)
print("ALL d(phi')/deps recurrence matches exact:", ok2)
