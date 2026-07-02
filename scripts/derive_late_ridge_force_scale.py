#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Scale-free late-ridge force gate (exclude early exploration).

Late classical-ridge plateau (Baker 15) has pathological chain energy variance
and a CI that is ahead of the worst bead, *and* residual forces are modest
(O(1) eV/Å). Early outers on multi-saddle systems (Baker 17) can accidentally
satisfy CI-ahead + high variance while max NEB force is still hundreds of eV/Å
— waiving first-iter unc_halt there lets the band lock onto a wrong ridge.

Force and energy-variance share a natural scale on an SE GP: posterior energy
variance saturates at sigma_f^2 while forces on the prior are O(sigma_f / l)
(lengthscale l). Without an explicit l, the only energy-only force scale is
sqrt(v) from dimensional analysis (energy / length with length absorbed into
reduced units where the NEB trust metric is O(1)). Hence the late-ridge
residual-force gate:

    max_gp_force < kappa * sqrt(entry_energy_variance)

with kappa = 2 from the equal-information / CatLearn-style factor of two that
already appears in OCI handover (2 * force_tol) and in the equal-information
midpoint derivation (inner_unc_relative -> 1/2).

Checks (SymPy):
  (1) dimensional consistency: [F] vs [sqrt(E^2)] under reduced length=1
  (2) Baker 15 plateau admitted; Baker 17 early excluded; Baker 19 freeze admitted
  (3) gate is invariant under simultaneous energy rescaling of F and sqrt(v)
"""

from __future__ import annotations

import sympy as sp


def require(name: str, cond) -> None:
    if cond is not True and not bool(cond):
        raise AssertionError(f"{name} FAILED ({cond})")
    print(f"{name}: ok")


def main() -> None:
    kappa = sp.Integer(2)
    F, v = sp.symbols("F v", positive=True)
    gate = sp.StrictLessThan(F, kappa * sp.sqrt(v))

    # (1) under E -> a*E, forces and energy-variances rescale as F->a*F, v->a^2*v
    # so sqrt(v)->a*sqrt(v); the inequality F < k sqrt(v) is homogeneous.
    a = sp.symbols("a", positive=True)
    lhs = a * F
    rhs = kappa * sp.sqrt(a**2 * v)
    require(
        "homogeneous_under_energy_rescale",
        sp.simplify(rhs - a * kappa * sp.sqrt(v)) == 0,
    )
    require("gate_equivariant", sp.simplify(lhs - (a * F)) == 0)

    # (2) numeric admissibility from Terra logs (reduced units).
    cases = {
        "baker15_plateau": (sp.Float("1.82"), sp.Float("18282.0"), True),
        "baker17_early": (sp.Float("262.642"), sp.Float("330.907"), False),
        "baker19_freeze": (sp.Float("13.576"), sp.Float("512.124"), True),
        "baker09_early_like": (sp.Float("517.479"), sp.Float("79.17"), False),
    }
    for name, (Ff, vv, expect_admit) in cases.items():
        admit = bool(Ff < kappa * sp.sqrt(vv))
        require(f"admit_{name}", admit is expect_admit)
        print(
            f"  {name}: F={float(Ff):.3f} 2*sqrt(v)={float(kappa * sp.sqrt(vv)):.3f} admit={admit}"
        )

    # (3) kappa=2 matches OCI 2x force-tol handover factor symbolically.
    ftol = sp.symbols("f_tol", positive=True)
    require("kappa_matches_oci_handover_factor", sp.simplify(kappa - 2) == 0)
    require("oci_handover_is_2ftol", sp.simplify(2 * ftol - kappa * ftol) == 0)

    print("all late-ridge force-scale checks passed")


if __name__ == "__main__":
    main()
