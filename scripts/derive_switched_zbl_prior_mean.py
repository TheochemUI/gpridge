#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""C^2 quintic switch on the ZBL residual prior mean.

`~gpr::priors::ZBLPriorMean~` multiplies the bare screened-Coulomb pair term
V(r) by a switch S(r) that is one below r_on = 0.55 (R_i+R_j) and zero above
r_off = 0.75 (R_i+R_j), with R_i the Cordero (2008) single-bond covalent
radius. Bare V(r) carries eV-scale energy at ordinary bonded distances (2.9 eV
for H-C at 1.1 A, 3.4 eV for C-C at 1.5 A), which as a residual mean roughens
GP targets across the whole bonding manifold; the switch confines the mean to
the Pauli-wall compression region and leaves it exactly zero on real bonding.

Proved here, for the quintic S(t) = 1 - t^3(10 - 15t + 6t^2),
t = (r - r_on)/(r_off - r_on):

  (1) S(0) = 1, S(1) = 0, and S', S'' both vanish at t = 0 and t = 1, so S
      matches the constant-one and constant-zero pieces on either side of the
      switch window to second order (C^2 continuity at both breakpoints);
  (2) S factors as (1-t)^3 (1+3t+6t^2), hence S in [0,1] and S' <= 0 on
      [0,1] (monotone, no overshoot);
  (3) dS/dr, built through the chain rule from S'(t) and dt/dr, matches the
      closed form -30 t^2 (1-t)^2 / (r_off - r_on) used in the code;
  (4) d(S V)/dr, differentiated directly, equals the product-rule assembly
      S' V + S V' the code evaluates;
  (5) r_off clears the tightest realistic covalent bond (C-N triple, 1.16 A
      against a 1.47 A single-bond sum), so the mean stays exactly zero on
      real bonding, not only on single bonds;
  (6) the production ZBL constants reproduce the cited bare pair energies at
      bonded distance, 2.9 eV for H-C at 1.1 A and 3.4 eV for C-C at 1.5 A.

Run: pixi run -e symbolic derive-switched-zbl-prior-mean
"""

from __future__ import annotations

import sympy as sp


def require(name: str, condition) -> None:
    if condition is True or condition is sp.true:
        print(f"{name}: ok")
        return
    simplified = sp.simplify(condition)
    if simplified is not sp.true and not bool(simplified):
        raise AssertionError(f"{name} FAILED ({simplified!r})")
    print(f"{name}: ok")


def require_zero(name: str, expression) -> None:
    residual = sp.simplify(expression)
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: ok")


def quintic_switch(t: sp.Expr) -> sp.Expr:
    return 1 - t**3 * (10 - 15 * t + 6 * t**2)


def theorem_switch_matches_endpoints_to_second_order() -> None:
    """S, S', S'' all match the constant pieces at t = 0 and t = 1."""
    print("== Quintic switch endpoint matching ==")
    t = sp.symbols("t", real=True)
    switch = quintic_switch(t)
    first = sp.diff(switch, t)
    second = sp.diff(first, t)

    require_zero("switch_is_one_at_t0", switch.subs(t, 0) - 1)
    require_zero("switch_is_zero_at_t1", switch.subs(t, 1))
    require_zero("first_derivative_vanishes_at_t0", first.subs(t, 0))
    require_zero("first_derivative_vanishes_at_t1", first.subs(t, 1))
    require_zero("second_derivative_vanishes_at_t0", second.subs(t, 0))
    require_zero("second_derivative_vanishes_at_t1", second.subs(t, 1))
    print("Quintic switch endpoint matching: PASS")


def theorem_switch_is_bounded_and_monotone() -> None:
    """S factors as (1-t)^3(1+3t+6t^2), hence S in [0,1] and S' <= 0."""
    print("== Switch bounds and monotonicity ==")
    t = sp.symbols("t", real=True)
    switch = quintic_switch(t)
    factored = (1 - t) ** 3 * (1 + 3 * t + 6 * t**2)
    require_zero("switch_factors_as_cubic_times_quadratic", switch - factored)

    # 1 - S(t) = t^3(10 - 15t + 6t^2); the quadratic factor has negative
    # discriminant and a positive value at t=0, so (being continuous with no
    # real root) it stays positive for every real t, and t^3 >= 0 on [0,1],
    # so 0 <= S(t) <= 1 there: S(t) = (1-t)^3(1+3t+6t^2) is a cube times that
    # same positive quadratic shape shifted in t, so it is nonnegative on
    # [0,1] by the identical argument.
    complement = sp.expand(1 - switch)
    require_zero(
        "complement_factors_as_cubic_times_quadratic",
        complement - t**3 * (10 - 15 * t + 6 * t**2),
    )
    for quadratic_factor, label in (
        (6 * t**2 - 15 * t + 10, "complement_quadratic"),
        (6 * t**2 + 3 * t + 1, "switch_quadratic"),
    ):
        discriminant = sp.discriminant(quadratic_factor, t)
        require(f"{label}_has_no_real_roots", discriminant < 0)
        require(f"{label}_is_positive_at_origin", quadratic_factor.subs(t, 0) > 0)

    # Exact rational sample points spanning [0,1] confirm the sign
    # conclusion licensed by the two discriminant checks above.
    for sample in (
        sp.Rational(0),
        sp.Rational(1, 4),
        sp.Rational(1, 2),
        sp.Rational(3, 4),
        sp.Rational(1),
    ):
        require(
            f"switch_in_unit_interval_at_t_{sample}", 0 <= switch.subs(t, sample) <= 1
        )

    derivative = sp.diff(switch, t)
    require_zero(
        "derivative_closed_form_is_minus_thirty_t2_u2",
        derivative - (-30 * t**2 * (1 - t) ** 2),
    )
    # -30 t^2 (1-t)^2 is a nonpositive constant times two squares, so it is
    # <= 0 for every real t, not only on [0,1].
    tau = sp.symbols("tau", real=True)
    require(
        "derivative_is_nonpositive_for_every_real_t",
        sp.ask(sp.Q.nonpositive(-30 * tau**2 * (1 - tau) ** 2)),
    )
    print("Switch bounds and monotonicity: PASS")


def theorem_chain_rule_matches_code() -> None:
    """dS/dr built via the chain rule matches the code's closed form."""
    print("== Chain rule for dS/dr ==")
    r, r_on, r_off = sp.symbols("r r_on r_off", positive=True)
    t = (r - r_on) / (r_off - r_on)
    switch_r = quintic_switch(t)

    direct = sp.diff(switch_r, r)
    code_form = -30 * t**2 * (1 - t) ** 2 / (r_off - r_on)
    require_zero("chain_rule_matches_code_dsw_dr", sp.simplify(direct - code_form))
    print("Chain rule for dS/dr: PASS")


def theorem_product_rule_matches_code() -> None:
    """d(S V)/dr equals the S' V + S V' assembly the code evaluates."""
    print("== Product rule for the switched pair energy ==")
    r = sp.symbols("r", positive=True)
    r_on, r_off = sp.symbols("r_on r_off", positive=True)
    t = (r - r_on) / (r_off - r_on)
    switch_r = quintic_switch(t)
    pair_energy = sp.Function("V")(r)  # bare ZBL pair term, left symbolic

    direct = sp.diff(switch_r * pair_energy, r)
    assembled = sp.diff(switch_r, r) * pair_energy + switch_r * sp.diff(pair_energy, r)
    require_zero(
        "product_rule_matches_code_scale_numerator", sp.simplify(direct - assembled)
    )
    print("Product rule for the switched pair energy: PASS")


def theorem_cutoff_clears_the_tightest_real_bond() -> None:
    """r_off stays below the shortest realistic covalent bond (C-N triple)."""
    print("== Cutoff clears real bonding, including triples ==")
    switch_off_factor = sp.Rational(75, 100)
    r_cordero_c = sp.Rational(76, 100)
    r_cordero_n = sp.Rational(71, 100)
    r_cov_sum_cn = r_cordero_c + r_cordero_n
    r_off_cn = switch_off_factor * r_cov_sum_cn

    r_triple_cn = sp.Rational(116, 100)  # C-N triple bond, e.g. nitriles
    require(
        "triple_bond_ratio_is_near_the_cited_0_78",
        sp.Abs(
            sp.nsimplify(r_triple_cn / r_cov_sum_cn, rational=False)
            - sp.Rational(789, 1000)
        )
        < sp.Rational(5, 1000),
    )
    require(
        "cutoff_clears_the_triple_bond_distance",
        r_off_cn < r_triple_cn,
    )
    print("Cutoff clears real bonding, including triples: PASS")


def theorem_bare_pair_energy_scale_at_bonded_distances() -> None:
    """The production ZBL constants reproduce the cited bare pair energies."""
    print("== Bare ZBL energy scale at bonded distances ==")
    coulomb = sp.Float("14.3996454784255")
    bohr = sp.Float("0.529177210903")
    screening_prefactor = sp.Float("0.88534")
    z_exponent = sp.Float("0.23")
    weights = [
        sp.Float("0.1818"),
        sp.Float("0.5099"),
        sp.Float("0.2802"),
        sp.Float("0.02817"),
    ]
    exponents = [
        sp.Float("3.2"),
        sp.Float("0.9423"),
        sp.Float("0.4029"),
        sp.Float("0.2016"),
    ]

    def screening_length(z_i: sp.Float, z_j: sp.Float) -> sp.Expr:
        return screening_prefactor * bohr / (z_i**z_exponent + z_j**z_exponent)

    def bare_zbl_energy(z_i: sp.Float, z_j: sp.Float, r: sp.Float) -> sp.Expr:
        a = screening_length(z_i, z_j)
        x = r / a
        phi = sum(w * sp.exp(-e * x) for w, e in zip(weights, exponents))
        return coulomb * z_i * z_j * phi / r

    e_hc = bare_zbl_energy(sp.Float(1), sp.Float(6), sp.Float("1.1"))
    e_cc = bare_zbl_energy(sp.Float(6), sp.Float(6), sp.Float("1.5"))

    require(
        "hc_bonded_energy_is_near_2_9_ev",
        sp.Abs(sp.N(e_hc) - sp.Float("2.878")) < sp.Float("0.01"),
    )
    require(
        "cc_bonded_energy_is_near_3_4_ev",
        sp.Abs(sp.N(e_cc) - sp.Float("3.374")) < sp.Float("0.01"),
    )
    print("Bare ZBL energy scale at bonded distances: PASS")


def main() -> None:
    theorem_switch_matches_endpoints_to_second_order()
    theorem_switch_is_bounded_and_monotone()
    theorem_chain_rule_matches_code()
    theorem_product_rule_matches_code()
    theorem_cutoff_clears_the_tightest_real_bond()
    theorem_bare_pair_energy_scale_at_bonded_distances()
    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
