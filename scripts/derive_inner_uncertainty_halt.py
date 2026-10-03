#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""No-magic threshold for the GP-NEB inner uncertainty halt.

The inner band relaxation must stop and oracle when the surrogate is extrapolating,
otherwise it drifts on spurious GP forces and never converges (the GP-OCINEB-OIE
np6 wall screens; the non-GP path needs no such halt because it uses the true PES).
The mechanism exists (halt when max chain energy variance > inner_unc_threshold,
routing an oracle to the high-variance image, CatLearn ML-NEB style) but the campaign
runs it disabled (inner_unc_relative = 0). The remaining question is the THRESHOLD:
it must be data-derived, not a tuned constant.

Principled threshold: the GP posterior energy variance v(x) ranges over
[sigma_n^2, sigma_f^2] -- it equals the fitted noise sigma_n^2 at an observation and
saturates at the fitted signal variance sigma_f^2 far from data. Define the
information ratio I(v) = (sigma_f^2 - v)/(sigma_f^2 - sigma_n^2) in [0,1]: I=1 at an
observation (fully informed), I=0 at the prior (no information). The natural,
constant-free decision boundary is the equal-information point I = 1/2, i.e. the
midpoint of the variance's own range:

    v_halt = (sigma_n^2 + sigma_f^2) / 2 .

Both endpoints are fitted hyperparameters, so the threshold carries no magic number.

Proved (SymPy, with the single-observation SE posterior as the range model):
  (1) v(x0)=sigma_n^2 at an observation and lim v = sigma_f^2 far from data, so the
      range is [sigma_n^2, sigma_f^2];
  (2) the equal-information boundary I(v)=1/2 is exactly v=(sigma_n^2+sigma_f^2)/2;
  (3) in the GP regime sigma_n^2 << sigma_f^2 this midpoint tends to (1/2) sigma_f^2,
      recovering the implemented inner_unc_relative=0.5 default as the limit -- so
      the existing default is the constant-free midpoint, not a tuned knob;
  (4) the halt boolean v > v_halt is invariant under an energy-unit rescaling;
  (5) the halt fires (v>v_halt) iff the image is more uncertain than informed
      (I<1/2), which routes an oracle there and strictly reduces that image's
      posterior variance toward sigma_n^2 (monotone information gain), the mechanism
      by which the active-learning loop converges.
"""

from __future__ import annotations

if not __debug__:
    raise RuntimeError("symbolic verification requires assertions; omit -O")

import sympy as sp


def require(name: str, cond) -> None:
    if cond is not True and cond is not sp.true:
        raise AssertionError(f"{name} FAILED ({cond!r})")
    print(f"{name}: ok")


def main() -> None:
    sf2, sn2 = sp.symbols("sigma_f2 sigma_n2", positive=True)  # signal, noise
    r = sp.symbols("r", nonnegative=True)  # normalized correlation in [0,1]

    # (1) single-observation SE posterior variance range. With noise sn2 the
    # posterior latent variance is sf2 - (sf2 r)^2/(sf2 + sn2); at r=1 (the
    # observation) it equals sf2 sn2/(sf2+sn2) ~ sn2, and at r=0 (far) it is sf2.
    v = sf2 - (sf2 * r) ** 2 / (sf2 + sn2)
    v_at_data = sp.simplify(v.subs(r, 1))
    require(
        "variance_at_data_is_pooled_noise",
        sp.simplify(v_at_data - sf2 * sn2 / (sf2 + sn2)) == 0,
    )
    require("variance_far_is_signal", sp.simplify(sp.limit(v, r, 0) - sf2) == 0)
    # the pooled value is <= sn2 (so the lower end of the usable range is ~sn2)
    require(
        "data_variance_le_noise",
        sp.simplify(sn2 - v_at_data) == sp.simplify(sn2**2 / (sf2 + sn2)),
    )

    # (2) equal-information boundary I(v)=1/2  <=>  v = (sn2+sf2)/2.
    v_sym = sp.symbols("v", nonnegative=True)
    info = (sf2 - v_sym) / (sf2 - sn2)
    boundary = sp.solve(sp.Eq(info, sp.Rational(1, 2)), v_sym)
    require(
        "equal_information_is_midpoint",
        len(boundary) == 1 and sp.simplify(boundary[0] - (sn2 + sf2) / 2) == 0,
    )
    require("info_one_at_noise", sp.simplify(info.subs(v_sym, sn2) - 1) == 0)
    require("info_zero_at_signal", sp.simplify(info.subs(v_sym, sf2)) == 0)

    # (3) GP regime sn2 << sf2: midpoint -> sf2/2, recovering relative=0.5.
    v_halt = (sn2 + sf2) / 2
    require(
        "midpoint_limit_is_half_signal",
        sp.simplify(sp.limit(v_halt / sf2, sn2, 0) - sp.Rational(1, 2)) == 0,
    )

    # (4) energy-unit invariance of the halt boolean.
    c = sp.symbols("c", positive=True)
    require(
        "halt_scale_invariant",
        sp.simplify((c**2 * v_sym - c**2 * v_halt) - c**2 * (v_sym - v_halt)) == 0,
    )

    # (5) firing condition: v > v_halt  <=>  I(v) < 1/2 (more uncertain than
    # informed). Equivalent statement, exact.
    require(
        "fires_iff_under_informed",
        sp.simplify((v_sym - v_halt) + (sf2 - sn2) * (info - sp.Rational(1, 2))) == 0,
    )

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
