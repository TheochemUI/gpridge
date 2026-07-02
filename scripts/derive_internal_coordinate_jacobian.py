#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["sympy>=1.13"]
# ///
"""Derive the analytic primitive-internal-coordinate Jacobian rows."""

from __future__ import annotations

import sympy as sp


def require_zero(name: str, expr: sp.Expr) -> None:
    residual = sp.factor(sp.together(expr))
    if residual != 0:
        raise AssertionError(f"{name} residual is {residual}")
    print(f"{name}: zero")


def v(prefix: str) -> sp.Matrix:
    return sp.Matrix(sp.symbols(f"{prefix}x {prefix}y {prefix}z", real=True))


def cross(a: sp.Matrix, b: sp.Matrix) -> sp.Matrix:
    return sp.Matrix(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    )


def main() -> None:
    a = v("a")
    b = v("b")
    c = v("c")
    d = v("d")
    da = v("da")
    db = v("db")
    dc = v("dc")
    dd = v("dd")

    # Bond length r = ||b-a||.
    r_vec = b - a
    r2 = sp.simplify(r_vec.dot(r_vec))
    r = sp.sqrt(r2)
    variables = list(a) + list(b)
    expected = list(-r_vec / r) + list(r_vec / r)
    for idx, (got, want) in enumerate(
        zip([sp.diff(r, x) for x in variables], expected)
    ):
        require_zero(f"bond_grad_component_{idx}", got - want)

    # Angle theta = acos((u.v)/(|u||v|)), u=a-b, v=c-b.  Prove the
    # directional differential, which is what each Jacobian row applies to
    # a Cartesian perturbation.
    u = a - b
    w = c - b
    du = da - db
    dw = dc - db
    tt = sp.symbols("tt", real=True)
    ut = u + tt * du
    wt = w + tt * dw
    ru = sp.sqrt(u.dot(u))
    rw = sp.sqrt(w.dot(w))
    cos_theta = sp.simplify(u.dot(w) / (ru * rw))
    sin_theta = sp.sqrt(1 - cos_theta**2)
    cos_t = ut.dot(wt) / sp.sqrt(ut.dot(ut) * wt.dot(wt))
    dcos_expected = du.dot(w / (ru * rw) - cos_theta * u / (ru**2)) + dw.dot(
        u / (ru * rw) - cos_theta * w / (rw**2)
    )
    require_zero(
        "angle_cos_directional_derivative",
        sp.diff(cos_t, tt).subs(tt, 0) - dcos_expected,
    )
    z, dz = sp.symbols("z dz", real=True)
    require_zero(
        "acos_directional_derivative",
        sp.diff(sp.acos(z + tt * dz), tt).subs(tt, 0) + dz / sp.sqrt(1 - z**2),
    )
    dtheta_du = -(w / (ru * rw) - cos_theta * u / (ru**2)) / sin_theta
    dtheta_dw = -(u / (ru * rw) - cos_theta * w / (rw**2)) / sin_theta
    dtheta_expected = dtheta_du.dot(du) + dtheta_dw.dot(dw)
    require_zero(
        "angle_directional_derivative",
        dtheta_expected + dcos_expected / sin_theta,
    )

    # Torsion phi = atan2(numer, denom) with the same convention as C++:
    # dx1=b-a, dx2=c-b, dx3=d-c; n1=dx1 x dx2; n2=dx2 x dx3.
    t = sp.symbols("t", real=True)
    at = a + t * da
    bt = b + t * db
    ct = c + t * dc
    dt = d + t * dd
    dx1 = bt - at
    dx2 = ct - bt
    dx3 = dt - ct
    n1 = cross(dx1, dx2)
    n2 = cross(dx2, dx3)
    numer = sp.simplify(dx2.dot(cross(n1, n2)))
    denom = sp.sqrt(dx2.dot(dx2)) * n1.dot(n2)
    phi = sp.atan2(numer, denom)

    dx1_0 = b - a
    dx2_0 = c - b
    dx3_0 = d - c
    ddx1 = db - da
    ddx2 = dc - db
    ddx3 = dd - dc
    n1_0 = cross(dx1_0, dx2_0)
    n2_0 = cross(dx2_0, dx3_0)
    dn1 = cross(ddx1, dx2_0) + cross(dx1_0, ddx2)
    dn2 = cross(ddx2, dx3_0) + cross(dx2_0, ddx3)
    numer_0 = dx2_0.dot(cross(n1_0, n2_0))
    denom_0 = sp.sqrt(dx2_0.dot(dx2_0)) * n1_0.dot(n2_0)
    dnumer = ddx2.dot(cross(n1_0, n2_0)) + dx2_0.dot(
        cross(dn1, n2_0) + cross(n1_0, dn2)
    )
    dnorm_dx2 = dx2_0.dot(ddx2) / sp.sqrt(dx2_0.dot(dx2_0))
    ddenom = dnorm_dx2 * n1_0.dot(n2_0) + sp.sqrt(dx2_0.dot(dx2_0)) * (
        dn1.dot(n2_0) + n1_0.dot(dn2)
    )
    require_zero(
        "torsion_numerator_directional_derivative",
        sp.diff(numer, t).subs(t, 0) - dnumer,
    )
    require_zero(
        "torsion_denominator_directional_derivative",
        sp.diff(denom, t).subs(t, 0) - ddenom,
    )
    y, x, dy, dx = sp.symbols("y x dy dx", real=True)
    require_zero(
        "atan2_directional_derivative",
        sp.diff(sp.atan2(y + t * dy, x + t * dx), t).subs(t, 0)
        - (x * dy - y * dx) / (x**2 + y**2),
    )
    print("ALL_CHECKS_PASS")


if __name__ == "__main__":
    main()
