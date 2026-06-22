#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Symbolic NEB/CI stencil check for GP-OIE climbing-image activation.

References:
- Henkelman and Jonsson, J. Chem. Phys. 113, 9978 (2000), DOI 10.1063/1.1323224.
- Henkelman, Uberuaga, and Jonsson, J. Chem. Phys. 113, 9901 (2000),
  DOI 10.1063/1.1329672.
"""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(sp.simplify(expr)))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: 0")


def main() -> None:
    image_index, num_images = sp.symbols("image_index num_images", integer=True)
    two_sided_interior_stencil = sp.reduce_inequalities(
        [
            image_index - 1 > 0,
            image_index + 1 < num_images - 1,
        ],
        image_index,
    )
    expected_stencil_domain = sp.And(
        image_index > 1, image_index < num_images - 2
    )
    mismatch = sp.simplify_logic(
        sp.Xor(two_sided_interior_stencil, expected_stencil_domain)
    )
    if mismatch != sp.false:
        raise AssertionError(
            "interior stencil domain mismatch: "
            f"{two_sided_interior_stencil}"
        )
    print(f"two_sided_interior_stencil: {two_sided_interior_stencil}")

    x_im1, y_im1, x_i, y_i, x_ip1, y_ip1 = sp.symbols(
        "x_im1 y_im1 x_i y_i x_ip1 y_ip1", real=True
    )
    e_im1, e_i, e_ip1 = sp.symbols("e_im1 e_i e_ip1", real=True)
    fx_i, fy_i, spring_constant = sp.symbols(
        "fx_i fy_i spring_constant", real=True
    )

    tangent = sp.Matrix([x_ip1 - x_im1, y_ip1 - y_im1])
    tangent_norm_sq = tangent.dot(tangent)
    true_force = sp.Matrix([fx_i, fy_i])
    spring_force = spring_constant * sp.Matrix(
        [(x_ip1 - x_i) - (x_i - x_im1), (y_ip1 - y_i) - (y_i - y_im1)]
    )
    force_parallel = (true_force.dot(tangent) / tangent_norm_sq) * tangent
    force_perp = true_force - force_parallel
    neb_force = force_perp + spring_force
    climbing_force = true_force - 2 * force_parallel

    for name, expr in [
        (
            "neb_excludes_second_left_neighbor",
            sp.diff(neb_force[0], sp.Symbol("x_im2")) +
            sp.diff(neb_force[1], sp.Symbol("y_im2")),
        ),
        (
            "neb_excludes_second_right_neighbor",
            sp.diff(neb_force[0], sp.Symbol("x_ip2")) +
            sp.diff(neb_force[1], sp.Symbol("y_ip2")),
        ),
        (
            "climbing_excludes_second_left_neighbor",
            sp.diff(climbing_force[0], sp.Symbol("x_im2")) +
            sp.diff(climbing_force[1], sp.Symbol("y_im2")),
        ),
        (
            "climbing_excludes_second_right_neighbor",
            sp.diff(climbing_force[0], sp.Symbol("x_ip2")) +
            sp.diff(climbing_force[1], sp.Symbol("y_ip2")),
        ),
        ("neb_excludes_second_left_energy", sp.diff(neb_force[0], sp.Symbol("e_im2"))),
        ("neb_excludes_second_right_energy", sp.diff(neb_force[0], sp.Symbol("e_ip2"))),
    ]:
        require_zero(name, expr)

    for name, expr in [
        ("neb_depends_on_left_position", sp.diff(neb_force[0], x_im1)),
        ("neb_depends_on_center_position", sp.diff(neb_force[0], x_i)),
        ("neb_depends_on_right_position", sp.diff(neb_force[0], x_ip1)),
        ("climb_depends_on_left_position", sp.diff(climbing_force[0], x_im1)),
        ("climb_depends_on_right_position", sp.diff(climbing_force[0], x_ip1)),
        ("climb_uses_center_true_force", sp.diff(climbing_force[0], fx_i)),
    ]:
        if sp.simplify(expr) == 0:
            raise AssertionError(f"{name} unexpectedly vanished")
        print(f"{name}: nonzero")

    up_tangent = x_ip1 - x_i
    down_tangent = x_i - x_im1
    energy_weighted_tangent = sp.Piecewise(
        (up_tangent, sp.And(e_ip1 > e_i, e_i > e_im1)),
        (down_tangent, sp.And(e_ip1 < e_i, e_i < e_im1)),
        (up_tangent + down_tangent, True),
    )
    for far_energy in (sp.Symbol("e_im2"), sp.Symbol("e_ip2")):
        require_zero(
            f"energy_weighted_tangent_excludes_{far_energy}",
            sp.diff(energy_weighted_tangent, far_energy),
        )

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
