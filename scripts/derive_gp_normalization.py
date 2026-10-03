#!/usr/bin/env python3
"""Symbolic coordinate and observation-unit transforms for a derivative GP.

The training target of a gradient-enhanced GP is

    y = [ E_1 .. E_N ,  G_1 .. G_N ]            (energies, then gradient blocks)

with E in energy units and G = grad E in energy/length units. A single output
standardization need not give both blocks unit empirical variance. Coordinate
scaling obeys the chain rule; separate observation scaling is also valid when
the observation operators and covariance transform with the targets. Empirical
standard deviations must be positive for their ratio to define a coordinate
unit, which does not determine the statistical kernel length scale or priors.

No finite differences: every derivative is symbolic (sympy.diff).

Run: python3 scripts/derive_gp_normalization.py
"""

from __future__ import annotations

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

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
#         x~ = x / ell_unit    (a coordinate unit, not a kernel parameter)
#         E~ = (E - mu_E)/sigma_E
#    Then the gradient of the standardized energy w.r.t. the normalized input is
#    (chain rule, symbolic):
# ---------------------------------------------------------------------------
banner("2. Coordinate units when both empirical standard deviations are positive")

sE, sG, mu = sp.symbols("sigma_E sigma_G mu_E", positive=True, real=True)
input_unit = sp.symbols("ell_unit", positive=True)
t = sp.symbols("t", real=True)  # a path parameter
E = sp.Function("E")(t)  # energy along the path
# raw gradient g = dE/dx ; model x(t) so that dE/dx is a symbol g:
g = sp.symbols("g", real=True)

# E~ = (E - mu)/sigma_E  ->  dE~/dx = (1/sigma_E) dE/dx = g/sigma_E
dEtilde_dx = g / sE
# x~ = x/l  ->  dx/dx~ = l  ->  dE~/dx~ = (dE~/dx)(dx/dx~) = g*l/sigma_E
dEtilde_dxtilde = dEtilde_dx * input_unit
print(
    "dE~/dx~ =", dEtilde_dxtilde, "  (gradient of standardized E in normalized input)"
)

# We want the gradient TARGET, standardized to unit variance, to equal dE~/dx~.
# The unit-variance gradient target is g~ = g/sigma_G. Impose g~ = dE~/dx~:
eq = sp.Eq(g / sG, dEtilde_dxtilde)
l_solution = sp.solve(eq, input_unit)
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
# 4. Dependence on the empirical statistics.
# ---------------------------------------------------------------------------
banner(
    "4. No explicit image-count factor; empirical statistics still depend on samples"
)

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
print("The statistics can change when images are added, and either spread can vanish.")

banner("DERIVATION OK")
print(
    "Coordinate-transform identities (positive spreads required):\n"
    "  * coordinate unit   ell_unit = sigma_E / sigma_G\n"
    "  * energy target      E~  = (E - mu_E)/sigma_E\n"
    "  * gradient target    g~  = g / sigma_G\n"
    "  * predict: E = sigma_E*E~+mu_E ; grad = sigma_G*g~ ; var = sigma_E^2*var~\n"
    "  * physical kernel parameters and priors must transform consistently\n"
    "  * this coordinate unit is not a derivation of a statistical length-scale prior\n"
    "  * zero empirical spread requires a declared positive physical unit or\n"
    "    covariance equilibration; see derive_observation_equilibration.py\n"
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
KEg_required = sp.diff(KEE_s, xp)  # an unscaled derivative observation operator
ratio = sp.simplify(KEg_s / KEg_required)
print("(DKD)_Eg / d/dx'(DKD)_EE =", ratio, "  (== 1 only if sigma_E == sigma_G)")
assert sp.simplify(ratio - sE / sG) == 0
KEg_operator = (sE / sG) * sp.diff(KEE_s, xp)
assert sp.simplify(KEg_s - KEg_operator) == 0
print("The scaled gradient operator is (sigma_E/sigma_G)*d/dx on E/sigma_E.")
print("With that operator, independent row scaling and the congruent covariance agree.")
print(
    "Physical gradients remain derivatives of the same latent energy after unscaling."
)
print("Noise and jitter transform with the covariance; their relative physical values")
print("are a statistical choice rather than a consequence of the 1-to-3N row count.")
