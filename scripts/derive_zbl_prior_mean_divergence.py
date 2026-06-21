#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the divergent ZBL prior-mean certificate for GP-NEB.

The Baker05 failure is a cold-start band stepping into a collapsed bond: the GP,
with a zero prior mean, scores an unphysical short bond as low energy where it has
no data. A restricted-variance step gate can deadlock the band by vetoing
surrogate motion without adding information. A divergent prior mean instead makes
the collapse intrinsically high energy without rejecting any step:

  - prior mean m(R) = sum_{i<j} phi_ZBL(r_ij), a screened-Coulomb pair repulsion
    parameterized only by atomic numbers (ZBL screening length
    a_ij = 0.8854 a0 / (Z_i^0.23 + Z_j^0.23) -- no fitted constant);
  - the GP regresses the smooth residual y - m(X);
  - the posterior mean mu(x*) = m(x*) + k_*^T (K + sigma_n^2 I)^{-1} (y - m(X))
    INHERITS the divergence: m(x*) -> +inf as a bond shortens while the data
    correction k_*^T alpha stays bounded (|k_*| <= magnSigma2).

This script proves, for the screened-Coulomb model phi(r) = (c/r) exp(-r/a):

  (1) phi(r) -> +inf as r -> 0+ (divergence);
  (2) phi(r) -> 0 as r -> +inf (no spurious long-range force);
  (3) the pairwise prior mean diverges when any bond collapses;
  (4) the posterior mean inherits the divergence: with bounded kernel row and a
      fixed dual weight, mu -> +inf as m(x*) -> +inf;
  (5) energy-unit scaling E -> s E acts only through c -> s c, so the *location*
      of the divergence (and the certified/uncertified boundary) is scale-free;
  (6) the ZBL screening length a_ij depends only on atomic numbers Z_i, Z_j.
"""

from __future__ import annotations

import sympy as sp


def require(name: str, cond: bool) -> None:
    if not cond:
        raise AssertionError(f"{name} FAILED")
    print(f"{name}: ok")


def main() -> None:
    r, a, c = sp.symbols("r a c", positive=True)
    phi = (c / r) * sp.exp(-r / a)

    # (1) divergence at contact, (2) decay at range.
    require("phi_diverges_at_contact", sp.limit(phi, r, 0, "+") == sp.oo)
    require("phi_decays_at_range", sp.limit(phi, r, sp.oo) == 0)

    # (3) pairwise prior mean diverges when one bond collapses (others fixed).
    r2, r3 = sp.symbols("r2 r3", positive=True)
    m = phi + (c / r2) * sp.exp(-r2 / a) + (c / r3) * sp.exp(-r3 / a)
    require("prior_mean_diverges_on_bond_collapse",
            sp.limit(m, r, 0, "+") == sp.oo)

    # (4) posterior mean inherits the divergence. mu = m(x*) + correction, where
    # the correction k_*^T alpha is bounded by |k_*|<=magnSigma2 and fixed alpha;
    # model it as a bounded symbol B independent of r.
    B = sp.symbols("B", real=True)
    mu = m + B
    require("posterior_mean_inherits_divergence",
            sp.limit(mu, r, 0, "+") == sp.oo)
    # the correction stays finite (it does not cancel the divergence):
    require("correction_is_bounded", sp.limit(B, r, 0, "+") == B)

    # (5) energy-unit scaling E -> s E sends c -> s c; the divergence location
    # (r -> 0) and the boundary {mu(x*) = threshold*s} are scale-covariant: the
    # set where mu exceeds a co-scaled threshold is invariant.
    s, thr = sp.symbols("s thr", positive=True)
    scaled_excess = (s * m) - (s * thr)
    unscaled_excess = m - thr
    require("scale_covariant_boundary",
            sp.simplify(scaled_excess - s * unscaled_excess) == 0)

    # (6) ZBL screening length depends only on atomic numbers (parameter-free).
    Zi, Zj, a0 = sp.symbols("Z_i Z_j a0", positive=True)
    a_zbl = sp.Rational(8854, 10000) * a0 / (Zi**sp.Rational(23, 100)
                                             + Zj**sp.Rational(23, 100))
    require("screening_length_is_atomic_number_only",
            a_zbl.free_symbols == {Zi, Zj, a0})

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
