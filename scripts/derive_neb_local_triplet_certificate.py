#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.12"]
# ///
"""Symbolic checks for the NEB local-triplet saddle certificate."""

import sympy as sp


def assert_nonzero(expr: sp.Expr, name: str) -> None:
    if sp.simplify(expr) == 0:
        raise SystemExit(f"{name} unexpectedly vanished")


def derive_climbing_image_tangent_dependency() -> None:
    txp, typ, txm, tym = sp.symbols("txp typ txm tym", real=True)
    a, b = sp.symbols("a b", positive=True)
    gx, gy = sp.symbols("gx gy", real=True)

    tau = sp.Matrix([a * txp + b * txm, a * typ + b * tym])
    grad = sp.Matrix([gx, gy])
    tau_norm_sq = sp.simplify(tau.dot(tau))
    force = -grad + 2 * sp.simplify(grad.dot(tau)) * tau / tau_norm_sq

    assert_nonzero(sp.diff(force[0], a), "CI force must depend on upper tangent weight")
    assert_nonzero(sp.diff(force[0], b), "CI force must depend on lower tangent weight")
    assert_nonzero(sp.diff(force[0], txp), "CI force must depend on upper image position")
    assert_nonzero(sp.diff(force[0], txm), "CI force must depend on lower image position")
    assert_nonzero(sp.diff(force[0], gx), "CI force must depend on true CI gradient")


def derive_neighbor_stencil_dependency() -> None:
    x_l2, x_l, x_c, x_r, x_r2 = sp.symbols("x_l2 x_l x_c x_r x_r2", real=True)
    k_ll, k_lc, k_cr, k_rr = sp.symbols("k_ll k_lc k_cr k_rr", positive=True)

    left_neighbor_spring = k_lc * (x_c - x_l) - k_ll * (x_l - x_l2)
    right_neighbor_spring = k_rr * (x_r2 - x_r) - k_cr * (x_r - x_c)
    far_left_spring = k_ll * (x_l - x_l2)
    far_right_spring = k_rr * (x_r2 - x_r)

    assert_nonzero(
        sp.diff(left_neighbor_spring, x_c),
        "left neighbour force must depend on CI position",
    )
    assert_nonzero(
        sp.diff(right_neighbor_spring, x_c),
        "right neighbour force must depend on CI position",
    )
    if sp.simplify(sp.diff(far_left_spring, x_c)) != 0:
        raise SystemExit("off-stencil left force depends on CI position")
    if sp.simplify(sp.diff(far_right_spring, x_c)) != 0:
        raise SystemExit("off-stencil right force depends on CI position")


def main() -> None:
    derive_climbing_image_tangent_dependency()
    derive_neighbor_stencil_dependency()
    print("NEB saddle certificate is local to the CI triplet")


if __name__ == "__main__":
    main()
