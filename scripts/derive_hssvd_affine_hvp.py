#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.12"]
# ///
"""Symbolic checks for the affine HS-SVD posterior-mean Hessian action."""

import sympy as sp


def check_zero(name: str, expr: sp.Expr) -> None:
    reduced = sp.factor(sp.simplify(expr))
    if reduced != 0:
        raise AssertionError(f"{name} did not simplify to zero: {reduced}")


def main() -> None:
    sqrt2 = sp.sqrt(2)
    t = sp.symbols("t")
    sigma2, tau = sp.symbols("sigma2 tau", positive=True)

    r1, r2 = sp.symbols("r1 r2")
    dr1, dr2 = sp.symbols("dr1 dr2")
    b, bu1, bu2 = sp.symbols("b bu1 bu2")
    db, dbu1, dbu2 = sp.symbols("db dbu1 dbu2")
    n1, n2 = sp.symbols("n1 n2")
    dn1, dn2 = sp.symbols("dn1 dn2")
    nu11, nu12, nu21, nu22 = sp.symbols("nu11 nu12 nu21 nu22")
    dnu11, dnu12, dnu21, dnu22 = sp.symbols("dnu11 dnu12 dnu21 dnu22")

    r = sp.Matrix([r1 + t * dr1, r2 + t * dr2])
    b_t = b + t * db
    bu_t = sp.Matrix([bu1 + t * dbu1, bu2 + t * dbu2])
    n_t = sp.Matrix([n1 + t * dn1, n2 + t * dn2])
    nu_t = sp.Matrix(
        [
            [nu11 + t * dnu11, nu12 + t * dnu12],
            [nu21 + t * dnu21, nu22 + t * dnu22],
        ]
    )
    scale = sp.exp(-(r.dot(r)))

    h = b_t + sqrt2 * r.dot(n_t)
    gu = scale * (bu_t + sqrt2 * nu_t.T * r)
    gr = scale * (-2 * r * h + sqrt2 * n_t)

    scale0 = sp.exp(-(r1**2 + r2**2))
    dscale = -2 * scale0 * (r1 * dr1 + r2 * dr2)
    h0 = b + sqrt2 * (r1 * n1 + r2 * n2)
    dh = db + sqrt2 * (dr1 * n1 + dr2 * n2 + r1 * dn1 + r2 * dn2)
    gu0_arg = sp.Matrix(
        [
            bu1 + sqrt2 * (r1 * nu11 + r2 * nu21),
            bu2 + sqrt2 * (r1 * nu12 + r2 * nu22),
        ]
    )
    dgu_arg = sp.Matrix(
        [
            dbu1
            + sqrt2 * (dr1 * nu11 + dr2 * nu21 + r1 * dnu11 + r2 * dnu21),
            dbu2
            + sqrt2 * (dr1 * nu12 + dr2 * nu22 + r1 * dnu12 + r2 * dnu22),
        ]
    )
    dgu_expected = dscale * gu0_arg + scale0 * dgu_arg

    w0 = sp.Matrix(
        [
            -2 * r1 * h0 + sqrt2 * n1,
            -2 * r2 * h0 + sqrt2 * n2,
        ]
    )
    dw = sp.Matrix(
        [
            -2 * dr1 * h0 - 2 * r1 * dh + sqrt2 * dn1,
            -2 * dr2 * h0 - 2 * r2 * dh + sqrt2 * dn2,
        ]
    )
    dgr_expected = dscale * w0 + scale0 * dw

    for i in range(2):
        check_zero(
            f"dgu[{i}]",
            sp.diff(gu[i], t).subs(t, 0) - dgu_expected[i],
        )
        check_zero(
            f"dgr[{i}]",
            sp.diff(gr[i], t).subs(t, 0) - dgr_expected[i],
        )

    lam_cut = sigma2 * tau / (1 - tau)
    check_zero(
        "posterior_shrinkage_threshold",
        (lam_cut / (lam_cut + sigma2)) - tau,
    )

    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
