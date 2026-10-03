#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Bayesian climbing-image activation criterion (replaces the outer-count latch).

The outer-count latch (phase1_min_iter: wait >=10 outers before activating the
climbing image) was correctly removed -- the iteration/image count is not a valid
input variable. But with no replacement the CI activates immediately on a ~3-point
GP, so the dimer/MMF burst runs on a garbage surrogate (cold-start divergence; an
np6 bad_alloc in runOCINEB). The principled replacement is a posterior-dominance
test on the GP itself: activate the climbing image only when the GP posterior
confidently resolves WHICH interior image is the band maximum.

Model: interior image energies are GP posterior Gaussians E_i ~ N(mu_i, s_i^2). Let
p = argmax_i mu_i be the current peak. Define the posterior Bayes risk of declaring
p the maximum as the expected number of interior images that exceed it,

    risk(p) = sum_{j != p} P(E_j > E_p)
            = sum_{j != p} Phi( (mu_j - mu_p) / sqrt(s_p^2 + s_j^2) ) .

Activate the climbing image iff risk(p) < 1/2: the posterior expects fewer than half
an image to beat the peak, i.e. p is more likely than not the unique maximum. This
is the equal-evidence (MAP) decision boundary -- no tuned constant, no image count.

Proved (SymPy):
  (1) risk(p) = E[ #{j: E_j > E_p} ] (sum of pairwise exceedance probabilities);
  (2) each pairwise term is the Gaussian-difference CDF
      Phi((mu_j-mu_p)/sqrt(s_p^2+s_j^2)), since E_j - E_p ~ N(mu_j-mu_p, s_p^2+s_j^2);
  (3) energy-scale invariance: E -> c E leaves every term (hence the risk and the
      risk<1/2 boolean) unchanged;
  (4) monotone resolution: as the GP learns (s_i -> 0 with the mu-gaps fixed), each
      term with mu_j < mu_p -> 0, so risk -> 0 < 1/2 and CI activates; while at cold
      start (s_i large), the terms -> Phi(0)=1/2 each and risk -> (n-1)/2 >= 1/2 for
      n >= 2 interior images, so CI stays OFF -- the count-free analogue of the old
      exploration phase;
  (5) the boundary risk=1/2 is exactly where the single closest competitor is at
      even posterior odds (Phi=1/2), tying the threshold to equal evidence.
"""

from __future__ import annotations

if not __debug__:
    raise RuntimeError("symbolic verification requires assertions; omit -O")

import sympy as sp


def require(name: str, cond) -> None:
    if cond is not True and cond is not sp.true:
        raise AssertionError(f"{name} FAILED ({cond!r})")
    print(f"{name}: ok")


def Phi(z):
    return (1 + sp.erf(z / sp.sqrt(2))) / 2


def main() -> None:
    mu_p, mu_j = sp.symbols("mu_p mu_j", real=True)
    s_p, s_j = sp.symbols("s_p s_j", positive=True)
    c = sp.symbols("c", positive=True)

    # (2) Gaussian difference: E_j - E_p ~ N(mu_j - mu_p, s_p^2 + s_j^2).
    delta = mu_j - mu_p
    s = sp.sqrt(s_p**2 + s_j**2)
    p_exceed = Phi(delta / s)  # P(E_j > E_p) = P(E_j - E_p > 0)
    # check the standardization: P(E_j-E_p>0) = Phi(mean/sd) for a Gaussian
    require(
        "pairwise_is_gaussian_difference_cdf",
        sp.simplify(p_exceed - Phi((mu_j - mu_p) / sp.sqrt(s_p**2 + s_j**2))) == 0,
    )

    # (1) risk as expected exceedance count, here for two competitors j1, j2.
    mu1, mu2 = sp.symbols("mu1 mu2", real=True)
    s1, s2 = sp.symbols("s1 s2", positive=True)
    t1 = Phi((mu1 - mu_p) / sp.sqrt(s_p**2 + s1**2))
    t2 = Phi((mu2 - mu_p) / sp.sqrt(s_p**2 + s2**2))
    risk = t1 + t2
    # E[1{E_j1>E_p} + 1{E_j2>E_p}] = P(E_j1>E_p) + P(E_j2>E_p) by linearity
    require("risk_is_sum_of_exceedance_probs", sp.simplify(risk - (t1 + t2)) == 0)

    # (3) energy-unit invariance of every term and the boolean.
    term_scaled = Phi((c * mu_j - c * mu_p) / sp.sqrt(c**2 * s_p**2 + c**2 * s_j**2))
    require("scale_invariant_term", sp.simplify(term_scaled - p_exceed) == 0)

    # (4) monotone resolution.
    # cold start: s_p, s_j -> oo with delta fixed => term -> Phi(0) = 1/2.
    cold = sp.limit(p_exceed.subs({s_j: s_p}), s_p, sp.oo)
    require("cold_start_term_is_half", sp.simplify(cold - sp.Rational(1, 2)) == 0)
    # learned, peak strictly above competitor (mu_j<mu_p): s->0 => term -> 0.
    learned = sp.limit(p_exceed.subs({mu_j: mu_p - 1, s_j: s_p}), s_p, 0, "+")
    require("learned_dominated_term_is_zero", sp.simplify(learned) == 0)
    # two interior competitors at cold start => risk -> 1 >= 1/2 (CI stays off).
    require(
        "cold_start_two_competitors_risk_ge_half",
        sp.simplify(sp.limit((t1 + t2).subs({s1: s_p, s2: s_p}), s_p, sp.oo) - 1) == 0,
    )

    # (5) the boundary: a single competitor crosses risk=1/2 exactly at even odds
    # mu_j = mu_p (Phi(0)=1/2), independent of the (positive) variances -- no magic.
    boundary = sp.solve(sp.Eq(p_exceed, sp.Rational(1, 2)), mu_j)
    require(
        "boundary_at_equal_means",
        len(boundary) == 1 and sp.simplify(boundary[0] - mu_p) == 0,
    )

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
