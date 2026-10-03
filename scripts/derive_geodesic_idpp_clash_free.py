#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Pair-distance target bounds and limits of Cartesian IDPP fitting.

Positive endpoint distances give positive, bounded distance-linear and harmonic
pair targets. These scalar bounds do not establish that all targets admit a
common Cartesian embedding. Two collinear endpoint configurations below yield
harmonic midpoint targets that violate the triangle inequality.

The source in gpr/neb/IDPP.cpp builds pair targets, inserts Cartesian images,
relaxes them for finitely many steps, and reparameterizes Cartesian segments.
It does not compute an exact geodesic in an unregularized inverse-distance
metric. Its clipped pair force can vanish at coincident coordinates; the exact
two-atom example below evaluates those elementary formulas at such a point.

An exact continuous curve approaching zero separation has divergent variation
in its unregularized reciprocal distance. That conditional statement does not
certify the separation of a finite Cartesian seed band. The checks certify
algebraic identities and counterexamples, not compiled execution or GP search
performance.
"""

from __future__ import annotations

if not __debug__:
    raise RuntimeError("symbolic verification requires assertions; omit -O")

import sympy as sp


def require(name: str, cond) -> None:
    if cond is not True and cond is not sp.true:
        raise AssertionError(f"{name} FAILED ({cond!r})")
    print(f"{name}: ok")


def verify_pair_targets() -> None:
    t = sp.Symbol("t", nonnegative=True)
    dR, dP = sp.symbols("d_R d_P", positive=True)
    d = (1 - t) * dR + t * dP
    require("dist_interp_at_0", sp.simplify(d.subs(t, 0) - dR) == 0)
    require("dist_interp_at_1", sp.simplify(d.subs(t, 1) - dP) == 0)
    require("dist_interp_convex_low", sp.simplify((d - dR) - t * (dP - dR)) == 0)
    require("dist_interp_convex_high", sp.simplify((d - dP) - (1 - t) * (dR - dP)) == 0)

    rR, rP = sp.symbols("r_R r_P", positive=True)
    u = (1 - t) / rR + t / rP
    r_id = 1 / u
    require("invdist_interp_at_0", sp.simplify(r_id.subs(t, 0) - rR) == 0)
    require("invdist_interp_at_1", sp.simplify(r_id.subs(t, 1) - rP) == 0)

    # Ordered endpoints are a and a+gap. t=theta/(1+theta) covers [0,1);
    # the endpoint t=1 and exchange of endpoint order are checked separately.
    a = sp.Symbol("a", positive=True)
    gap, theta = sp.symbols("gap theta", nonnegative=True)
    fraction = theta / (1 + theta)
    denominator = a * (1 + theta) + gap
    ordered = r_id.subs({rR: a, rP: a + gap, t: fraction})
    lower_gap = a * gap * theta / denominator
    upper_gap = gap * (a + gap) / denominator
    require("harmonic_lower_gap_identity", sp.simplify(ordered - a - lower_gap) == 0)
    require(
        "harmonic_upper_gap_identity", sp.simplify(a + gap - ordered - upper_gap) == 0
    )
    require("harmonic_lower_gap_nonnegative", lower_gap.is_nonnegative)
    require("harmonic_upper_gap_nonnegative", upper_gap.is_nonnegative)
    require("harmonic_target_positive", sp.factor(ordered).is_positive)
    reversed_target = r_id.subs({rR: rP, rP: rR, t: 1 - t}, simultaneous=True)
    require(
        "harmonic_endpoint_order_symmetric", sp.simplify(reversed_target - r_id) == 0
    )

    rid_num = r_id.subs({rR: 2, rP: 3})
    samples = [rid_num.subs(t, sp.Rational(k, 10)) for k in range(11)]
    require("invdist_interp_bounded_below", sp.simplify(sp.Min(*samples) - 2) == 0)

    xA = (1 - t) * (-1) + t
    xB = (1 - t) - t
    r_cart = sp.Abs(xA - xB)
    require(
        "cart_endpoints_separated",
        sp.simplify(r_cart.subs(t, 0) - 2) == 0
        and sp.simplify(r_cart.subs(t, 1) - 2) == 0,
    )
    require(
        "cart_midpoint_collapses", sp.simplify(r_cart.subs(t, sp.Rational(1, 2))) == 0
    )
    eps = sp.Symbol("eps", positive=True)
    require(
        "invdist_arc_diverges_on_collapse",
        sp.limit(sp.Abs(1 / eps - 1), eps, 0, "+") == sp.oo,
    )


def verify_harmonic_targets_need_not_be_realizable() -> None:
    # The endpoints are Cartesian embeddings with all separations above the
    # floor in buildDTargetForFraction. Their harmonic targets need not be.
    initial = sp.Matrix([0, 1, 10])
    final = sp.Matrix([0, 9, 10])
    pairs = [(0, 1), (1, 2), (0, 2)]
    distances_initial = [sp.Abs(initial[i] - initial[j]) for i, j in pairs]
    distances_final = [sp.Abs(final[i] - final[j]) for i, j in pairs]
    require("initial_endpoint_distances", distances_initial == [1, 9, 10])
    require("final_endpoint_distances", distances_final == [9, 1, 10])
    targets = [
        2 * left * right / (left + right)
        for left, right in zip(distances_initial, distances_final)
    ]
    require(
        "harmonic_midpoint_targets",
        targets == [sp.Rational(9, 5), sp.Rational(9, 5), 10],
    )
    require("every_pair_target_is_positive", all(value > 0 for value in targets))
    require(
        "every_pair_target_is_endpoint_bounded",
        all(
            min(left, right) <= value <= max(left, right)
            for left, right, value in zip(distances_initial, distances_final, targets)
        ),
    )
    triangle_deficit = targets[2] - targets[0] - targets[1]
    require("harmonic_targets_violate_triangle", triangle_deficit == sp.Rational(32, 5))
    require("triangle_deficit_is_positive", triangle_deficit > 0)


def verify_coincident_pair_is_stationary_in_clipped_force() -> None:
    # geodesicSidppInterpolation with one interior image and alpha=1/2
    # inserts this coincident pair. Equal segment lengths give zero spring.
    initial = sp.Matrix([-1, 0, 0, 1, 0, 0])
    final = -initial
    midpoint = (initial + final) / 2
    pair_displacement = midpoint[:3, :] - midpoint[3:, :]
    require("inserted_pair_coincides", pair_displacement == sp.zeros(3, 1))
    target = sp.Integer(2)
    floor = sp.Rational(1, 10000)
    difference = floor - target
    # idppGradient multiplies its finite radial force by displacement/floor.
    weighted_radial = difference * (1 - 2 * difference / floor) / floor**4
    unweighted_radial = 2 * difference
    weighted_pair = weighted_radial * pair_displacement / floor
    unweighted_pair = unweighted_radial * pair_displacement / floor
    weighted_gradient = sp.Matrix.vstack(weighted_pair, -weighted_pair)
    unweighted_gradient = sp.Matrix.vstack(unweighted_pair, -unweighted_pair)
    require("clipped_weighted_gradient_is_zero", weighted_gradient == sp.zeros(6, 1))
    require(
        "clipped_unweighted_gradient_is_zero", unweighted_gradient == sp.zeros(6, 1)
    )
    clipped_energy = difference**2 / (2 * floor**4)
    require("clipped_collision_energy_is_finite", clipped_energy.is_finite)
    require("clipped_collision_energy_is_positive", clipped_energy > 0)
    tangent = (final - initial) / (final - initial).norm()
    spring = ((final - midpoint).norm() - (midpoint - initial).norm()) * tangent
    projected_force = -weighted_gradient + weighted_gradient.dot(tangent) * tangent
    require(
        "collective_collision_force_is_zero", projected_force + spring == sp.zeros(6, 1)
    )
    require(
        "full_target_collision_force_is_zero", -unweighted_gradient == sp.zeros(6, 1)
    )
    require(
        "collision_target_residual_is_nonzero", target - pair_displacement.norm() == 2
    )


def main() -> None:
    verify_pair_targets()
    verify_harmonic_targets_need_not_be_realizable()
    verify_coincident_pair_is_stationary_in_clipped_force()
    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
