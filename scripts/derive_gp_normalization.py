#!/usr/bin/env python3
"""Symbolic derivation of the scale-free normalization for the gradient-enhanced
GP surrogate used by GP-NEB.

Goal: make the GP operate in normalized coordinates so its hyperparameter priors
are O(1) and independent of the descriptor scale and of the NEB image count, with
NO magic constants. The training target of a gradient-enhanced GP is

    y = [ E_1 .. E_N ,  G_1 .. G_N ]            (energies, then gradient blocks)

with E in energy units and G = grad E in energy/length units. A single output
standardization cannot put both blocks on a common scale while preserving the
constraint that the gradient observations ARE the gradient of the energy. This
script derives the consistent choice and the un-normalization of predictions.

No finite differences: every derivative is symbolic (sympy.diff).

Run: python3 scripts/derive_gp_normalization.py
"""

from __future__ import annotations

import sympy as sp


def banner(msg: str) -> None:
    print("\n" + "=" * 72 + f"\n{msg}\n" + "=" * 72)


# ---------------------------------------------------------------------------
# 1. Squared-exponential kernel and its gradient-enhanced blocks (1-D in the
#    relevant descriptor direction; the multi-D / per-pairtype case is the
#    same per-coordinate with an ARD length scale l_k).
# ---------------------------------------------------------------------------
banner("1. SE kernel and gradient-enhanced covariance blocks")

x, xp, lengthscale, sf2 = sp.symbols("x x_prime l sigma_f2", positive=True, real=True)
# sf2 = signal variance (magnSigma2); l = length scale.
k_EE = sf2 * sp.exp(-((x - xp) ** 2) / (2 * lengthscale**2))

# Derivative-observation covariances (Solak 2003; Rasmussen-Williams sec 9.4):
#   cov(E(x), dE/dx'(x')) = d/dx' k_EE
#   cov(dE/dx(x), dE/dx'(x')) = d^2/dx dx' k_EE
k_Eg = sp.diff(k_EE, xp)
k_gg = sp.diff(k_EE, x, xp)
print("k_EE =", k_EE)
print("k_Eg = d k_EE / dx' =", sp.simplify(k_Eg))
print("k_gg = d^2 k_EE / dx dx' =", sp.simplify(k_gg))

# ---------------------------------------------------------------------------
# 2. The normalization. Let an arbitrary smooth energy surface E(x) have
#    training-set statistics: std of energies sigma_E, std of gradient
#    components sigma_G. Define normalized input and standardized energy:
#         x~ = x / l           (input scaling by the length scale)
#         E~ = (E - mu_E)/sigma_E
#    Then the gradient of the standardized energy w.r.t. the normalized input is
#    (chain rule, symbolic):
# ---------------------------------------------------------------------------
banner("2. Consistency: choose l so BOTH channels are unit-variance")

sE, sG, mu = sp.symbols("sigma_E sigma_G mu_E", positive=True, real=True)
t = sp.symbols("t", real=True)  # a path parameter
E = sp.Function("E")(t)  # energy along the path
# raw gradient g = dE/dx ; model x(t) so that dE/dx is a symbol g:
g = sp.symbols("g", real=True)

# E~ = (E - mu)/sigma_E  ->  dE~/dx = (1/sigma_E) dE/dx = g/sigma_E
dEtilde_dx = g / sE
# x~ = x/l  ->  dx/dx~ = l  ->  dE~/dx~ = (dE~/dx)(dx/dx~) = g*l/sigma_E
dEtilde_dxtilde = dEtilde_dx * lengthscale
print(
    "dE~/dx~ =", dEtilde_dxtilde, "  (gradient of standardized E in normalized input)"
)

# We want the gradient TARGET, standardized to unit variance, to equal dE~/dx~.
# The unit-variance gradient target is g~ = g/sigma_G. Impose g~ = dE~/dx~:
eq = sp.Eq(g / sG, dEtilde_dxtilde)
l_solution = sp.solve(eq, lengthscale)
print("Solve  g/sigma_G = g*l/sigma_E  for l  ->  l =", l_solution)
assert sp.simplify(l_solution[0] - sE / sG) == 0, "length scale must be sigma_E/sigma_G"
print("==> length scale  l = sigma_E / sigma_G   (units: eV / (eV/length) = length)")

# Verify both target blocks are then unit-variance.
l_star = sE / sG
gtilde = sp.simplify((g / sE) * l_star)  # = dE~/dx~ at l = l_star
print(
    "With l = sigma_E/sigma_G:  dE~/dx~ =",
    gtilde,
    " = g/sigma_G = unit-variance gradient target",
)
assert sp.simplify(gtilde - g / sG) == 0
# energy target E~ = (E-mu)/sigma_E has unit variance by construction.
print("Energy target E~ = (E-mu_E)/sigma_E : unit variance by construction.")
print("Both channels unit-variance AND G~ = grad_x~ E~ preserved (no inconsistency).")

# ---------------------------------------------------------------------------
# 3. Un-normalization of predictions (map normalized posterior back to physical
#    units). The GP is trained on (x~, E~, g~) and predicts E~*, var~*, grad~*.
# ---------------------------------------------------------------------------
banner("3. Un-normalization of posterior mean, gradient, variance")

Etil_star, vartil_star, gtil_star = sp.symbols(
    "Etilde_star vartilde_star gtilde_star", real=True
)
# Inverse of E~ = (E-mu)/sigma_E:
E_phys = sE * Etil_star + mu
# Posterior variance scales by sigma_E^2 (linear map of a Gaussian):
var_phys = sE**2 * vartil_star
# Physical gradient: g = sigma_G * g~  (inverse of g~ = g/sigma_G), equivalently
# g = (sigma_E / l) * (dE~/dx~) with l = sigma_E/sigma_G  ->  g = sigma_G * g~.
g_phys_from_block = sG * gtil_star
g_phys_from_chain = (sE / l_star) * gtil_star
print("E      =", E_phys)
print("var(E) =", var_phys)
print("grad E =", sp.simplify(g_phys_from_block), " (from gradient block)")
print("grad E =", sp.simplify(g_phys_from_chain), " (from input-chain rule)")
assert sp.simplify(g_phys_from_block - g_phys_from_chain) == 0, "two routes must agree"
print("Both un-normalization routes for the gradient agree.")

# ---------------------------------------------------------------------------
# 4. Scale / image-count independence check.
# ---------------------------------------------------------------------------
banner("4. No range_x, no image count anywhere")

free = set().union(
    l_star.free_symbols,
    E_phys.free_symbols,
    var_phys.free_symbols,
    g_phys_from_block.free_symbols,
)
print("Symbols the normalized GP depends on:", sorted(map(str, free)))
forbidden = {"range_x", "n_im", "N_images", "n_images"}
assert not (forbidden & set(map(str, free))), (
    "must not depend on range_x or image count"
)
print("Confirmed: depends only on data statistics (sigma_E, sigma_G, mu_E, g).")
print("           No range_x, no n_im, no magic constant.")

banner("DERIVATION OK")
print(
    "Implementation consequences:\n"
    "  * length scale seed  l_k = sigma_E / sigma_{G,k}   (per pairtype)\n"
    "  * energy target      E~  = (E - mu_E)/sigma_E\n"
    "  * gradient target    g~  = g / sigma_G\n"
    "  * magnSigma2 seed    = 1   (unit output variance)\n"
    "  * constSigma2        = 0   (centred)\n"
    "  * predict: E = sigma_E*E~+mu_E ; grad = sigma_G*g~ ; var = sigma_E^2*var~\n"
    "  * length-scale prior: weakly-informative / PC prior centred at 1 on the\n"
    "    normalized scale (the existing half-Student-t(4,1) is now correct);\n"
    "    the range_x/(n_im-1) hard floor is deleted.\n"
)


# ---------------------------------------------------------------------------
# 5. "Split natural scale": energy and force live on completely different
#    scales (eV vs eV/length). Can each target be normalized by its OWN std
#    (energy/sigma_E, force/sigma_G) independently in the RAW-descriptor
#    kernel? Check whether the rescaled gradient-enhanced kernel stays
#    self-consistent (force observation == gradient of the energy GP).
# ---------------------------------------------------------------------------
banner("5. Split natural scale: energy/sigma_E AND force/sigma_G separately")

KEE_s = k_EE / (sE**2)  # (D K D)_EE  with D = diag(1/sE on E, 1/sG on G)
KEg_s = k_Eg / (sE * sG)  # (D K D)_Eg
KEg_required = sp.diff(KEE_s, xp)  # consistency: Eg block must be d/dx' of EE block
ratio = sp.simplify(KEg_s / KEg_required)
print("(DKD)_Eg / d/dx'(DKD)_EE =", ratio, "  (== 1 only if sigma_E == sigma_G)")
assert sp.simplify(ratio - sE / sG) == 0
print("==> Independent /sigma_E,/sigma_G in the raw kernel is INCONSISTENT unless")
print("    sigma_E==sigma_G: the force target would NOT be the gradient of the")
print("    energy GP. The consistent realization ties the two scales through the")
print("    length scale l = sigma_E/sigma_G; the force scale sigma_G is fully")
print("    accounted for (kernel grad-prior var magnSigma2/l^2 = (sigma_G/sigma_E)^2")
print("    matches the force-data var). Per-pairtype force scales -> per-pairtype")
print("    l_k = sigma_E/sigma_{G,k} (ARD).")
