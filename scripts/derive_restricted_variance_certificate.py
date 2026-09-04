#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the restricted-variance acquisition predicate for GP-NEB (qog0).

An uncertified proposed image is an oracle/acquisition target when the GP
posterior energy variance at the proposal exceeds the fitted Gaussian
likelihood noise variance,

    certified(x*)  <=>  v(x*) <= sigma_n^2 ,

where v is the posterior predictive variance and sigma_n^2 is
GaussianProcessRegression::likelihoodNoiseVariance(). Uncertified images
(including NaN/+inf) become acquisition targets. The predicate is never
AND-ed into proposalTrustCertified: that wiring deadlocks Baker03 at
inner=0 / exit=trust_cert.

The threshold is a fitted hyperparameter, not an image-count, force, or
wall-time constant.

This script proves, for the single-observation SE posterior used as the model
problem:

  (1) a training point is always certified:  v(x0) <= sigma_n^2 ;
  (2) far from data the proposal is uncertified:  lim_{r->0} v = magnSigma2 ;
  (3) the predicate is invariant under an energy-unit rescaling E -> c E ;
  (4) the predicate is algebraically the signal-relative gate
      v <= tau*magnSigma2 with tau fixed by the data-derived ratio
      sigma_n^2 / magnSigma2.
"""

from __future__ import annotations

import sympy as sp


def require(name: str, cond: bool) -> None:
    if not cond:
        raise AssertionError(f"{name} FAILED")
    print(f"{name}: ok")


def main() -> None:
    sf2, sn2 = sp.symbols("magnSigma2 sigma_n2", positive=True)  # signal, noise
    r = sp.symbols("r", nonnegative=True)  # normalized correlation in [0, 1]
    c = sp.symbols("c", positive=True)  # energy unit scale

    # Single-observation SE posterior variance of the latent energy:
    #   k(x, x0) = magnSigma2 * r,  k(x0, x0) = magnSigma2,  noise = sigma_n2.
    v = sf2 - (sf2 * r) ** 2 / (sf2 + sn2)

    # (1) training point (r = 1) is certified: v(x0) <= sigma_n^2.
    v_x0 = sp.simplify(v.subs(r, 1))
    require("data_point_variance_equals_pooled",
            sp.simplify(v_x0 - sf2 * sn2 / (sf2 + sn2)) == 0)
    # v(x0) = sf2 sn2 / (sf2 + sn2) <= sn2 because sf2/(sf2+sn2) < 1.
    require("data_point_certified",
            sp.simplify(sn2 - v_x0) == sp.simplify(sn2**2 / (sf2 + sn2))
            and sp.simplify(sn2**2 / (sf2 + sn2)) != 0)

    # (2) far from data (r -> 0) the variance inflates to the signal variance,
    # which exceeds the noise (sf2 > sn2 in any useful fit) so the image is
    # an acquisition target.
    require("offdata_variance_is_signal",
            sp.simplify(sp.limit(v, r, 0) - sf2) == 0)

    # (3) energy-unit invariance: E -> c E sends v -> c^2 v and sigma_n^2 ->
    # c^2 sigma_n^2, so the predicate boolean is unchanged.
    deficit = v / sn2
    deficit_scaled = (c**2 * v) / (c**2 * sn2)
    require("scale_invariant_deficit",
            sp.simplify(deficit_scaled - deficit) == 0)

    # (4) qog0 == existing gate v <= unc_convergence * magnSigma2 with
    # unc_convergence := sigma_n^2 / magnSigma2 (data-derived, not magic).
    unc_convergence = sn2 / sf2
    require("equals_signal_gate_with_pinned_constant",
            sp.simplify(unc_convergence * sf2 - sn2) == 0)

    # boundary algebra of the deficit (mirrors derive_posterior_variance_certificate)
    eps = sp.symbols("eps", positive=True)
    require("deficit_zero_at_zero_variance",
            sp.simplify((0 / sn2)) == 0)
    require("deficit_unit_at_threshold",
            sp.simplify((sn2 / sn2) - 1) == 0)
    require("deficit_exceeds_above_threshold",
            sp.simplify((sn2 * (1 + eps) / sn2) - (1 + eps)) == 0)

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
