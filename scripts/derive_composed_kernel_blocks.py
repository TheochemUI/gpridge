#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["sympy==1.14.0"]
# ///
"""Derivative blocks of a composed energy-gradient kernel.

Differentiates the composition rules evaluated by KernelAlgebra:
squared exponential, Matern 5/2, constant, linear, sum, product, scale,
active coordinates (leading and trailing), per-species coordinate masks,
scalar warps and composed warps, linear pullbacks, Reynolds averages over
permutation groups, symmetric periodizations, and Kennedy-O'Hagan autoregressive blocks.

Emits the numeric reference included by KernelAlgebraTest.cpp and refuses a
stale header when invoked without --write.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import sympy as sp

s5 = sp.sqrt(5)
HEADER = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "gpr"
    / "covariance_functions"
    / "composed_kernel_reference.h"
)

X0, X1 = sp.Rational(3, 10), sp.Rational(-1, 5)
Y0, Y1 = sp.Rational(-1, 10), sp.Rational(2, 5)
L0, L1 = sp.Rational(4, 5), sp.Rational(11, 10)
V_SE = sp.Rational(13, 10)
V_M = sp.Rational(7, 10)
V_CONST = sp.Rational(9, 10)
LIN_W0, LIN_W1 = sp.Rational(3, 5), sp.Rational(6, 5)
LIN_C0, LIN_C1 = sp.Rational(1, 10), sp.Rational(-3, 10)
SCALE = sp.Rational(7, 10)
WARP_A = sp.Rational(1, 10)
SHIFT = sp.Rational(1, 2)
RHO = sp.Rational(3, 5)


def _q(dx0: sp.Expr, dx1: sp.Expr) -> sp.Expr:
    return (dx0 / L0) ** 2 + (dx1 / L1) ** 2


def _se(q: sp.Expr) -> sp.Expr:
    return V_SE * sp.exp(-q / 2)


def _matern(q: sp.Expr) -> sp.Expr:
    radius = sp.sqrt(q)
    return V_M * (1 + s5 * radius + sp.Rational(5, 3) * q) * sp.exp(-s5 * radius)


def _blocks(k: sp.Expr, x0, x1, y0, y1) -> dict[str, sp.Expr]:
    return {
        "ee": k,
        "ge0": sp.diff(k, x0),
        "eg1": sp.diff(k, y1),
        "gg01": sp.diff(k, x0, y1),
        "gg00": sp.diff(k, x0, y0),
    }


def _radial_kernel(radial, x0, x1, y0, y1) -> sp.Expr:
    return radial(_q(x0 - y0, x1 - y1))


def _reynolds(radial, x0, x1, y0, y1) -> sp.Expr:
    """|G|^-2 sum_{g,h} k(g x, h y) for G = {identity, swap(0, 1)}."""
    lefts = ((x0, x1), (x1, x0))
    rights = ((y0, y1), (y1, y0))
    total = sum(
        _radial_kernel(radial, a0, a1, b0, b1) for a0, a1 in lefts for b0, b1 in rights
    )
    return total / 4


def _period(radial, x0, x1, y0, y1, warp=None) -> sp.Expr:
    """|S|^-1 sum_{s,t} k(x + s, y + t) for S = {0, +SHIFT, -SHIFT} on axis 0."""
    shifts = (0, SHIFT, -SHIFT)
    warp = warp or (lambda t: t)
    total = sum(
        _radial_kernel(radial, warp(x0 + s), warp(x1), warp(y0 + t), warp(y1))
        for s in shifts
        for t in shifts
    )
    return total / len(shifts)


def _warp(t: sp.Expr) -> sp.Expr:
    return t + WARP_A * t**3


def _zero(expr: sp.Expr) -> None:
    expanded = sp.expand(expr)
    if expanded == 0 or sp.simplify(expanded) == 0:
        return
    raise AssertionError(expr)


def derive_rules() -> None:
    """Verify generic composition identities and concrete sample blocks."""
    t, s = sp.symbols("t s", real=True)
    f = sp.Function("f")
    g = sp.Function("g")
    h = sp.Function("h")
    prod = f(t, s) * g(t, s)
    _zero(sp.diff(prod, t) - (f(t, s).diff(t) * g(t, s) + f(t, s) * g(t, s).diff(t)))
    _zero(
        sp.diff(prod, t, s)
        - (
            f(t, s).diff(t, s) * g(t, s)
            + f(t, s).diff(t) * g(t, s).diff(s)
            + f(t, s).diff(s) * g(t, s).diff(t)
            + f(t, s) * g(t, s).diff(t, s)
        )
    )
    _zero(sp.diff(SCALE * f(t, s), t) - SCALE * f(t, s).diff(t))
    _zero(sp.diff(f(t, s) + g(t, s), t, s) - (f(t, s).diff(t, s) + g(t, s).diff(t, s)))
    # Distributivity of product over sum at mixed second-derivative level.
    _zero(
        sp.diff(f(t, s) * (g(t, s) + h(t, s)), t, s)
        - (sp.diff(f(t, s) * g(t, s), t, s) + sp.diff(f(t, s) * h(t, s), t, s))
    )

    u = sp.Function("u")
    v = sp.Function("v")
    pulled = f(u(t), v(s))
    _zero(sp.diff(pulled, t) - f(u(t), v(s)).diff(u(t)) * u(t).diff(t))
    _zero(
        sp.diff(pulled, t, s)
        - f(u(t), v(s)).diff(u(t), v(s)) * u(t).diff(t) * v(s).diff(s)
    )

    low = f(t, s)
    delta = g(t, s)
    _zero(sp.diff(RHO * low, t) - RHO * low.diff(t))
    _zero(
        sp.diff(RHO**2 * low + delta, t, s)
        - (RHO**2 * low.diff(t, s) + delta.diff(t, s))
    )

    x0, x1, y0, y1 = sp.symbols("x0 x1 y0 y1", real=True)
    se = _radial_kernel(_se, x0, x1, y0, y1)
    matern = _radial_kernel(_matern, x0, x1, y0, y1)
    sample = {x0: X0, x1: X1, y0: Y0, y1: Y1}
    concrete = sp.diff(se * matern, x0, y1) - (
        sp.diff(se, x0, y1) * matern
        + sp.diff(se, x0) * sp.diff(matern, y1)
        + sp.diff(se, y1) * sp.diff(matern, x0)
        + se * sp.diff(matern, x0, y1)
    )
    if abs(complex(concrete.subs(sample).evalf(30))) > 1e-18:
        raise AssertionError("concrete product rule missed the sample point")

    active_0 = _se(((x0 - y0) / L0) ** 2)
    if sp.diff(active_0, x1) != 0 or sp.diff(active_0, y1) != 0:
        raise AssertionError("inactive trailing coordinate leaked into active_0")

    active_1 = _se(((x1 - y1) / L1) ** 2)
    if sp.diff(active_1, x0) != 0 or sp.diff(active_1, y0) != 0:
        raise AssertionError("inactive leading coordinate leaked into active_1")

    invariant = _reynolds(_se, x0, x1, y0, y1)
    for swapped in ({x0: x1, x1: x0}, {y0: y1, y1: y0}):
        if sp.expand(invariant - invariant.subs(swapped, simultaneous=True)) != 0:
            raise AssertionError("Reynolds average is not invariant in one argument")

    period = _period(_se, x0, x1, y0, y1)
    reflected = period.subs({x0: y0, x1: y1, y0: x0, y1: x1}, simultaneous=True)
    if sp.expand(reflected - period) != 0:
        raise AssertionError("periodization is not symmetric")
    warped_period = _period(
        lambda q: _se(q), x0, x1, y0, y1, warp=lambda t: t + WARP_A * t**3
    )
    reflected = warped_period.subs({x0: y0, x1: y1, y0: x0, y1: x1}, simultaneous=True)
    if sp.expand(reflected - warped_period) != 0:
        raise AssertionError("periodization of a warped kernel is not symmetric")

    print(
        "composed kernel blocks: se, matern, constant, linear, sum, product, "
        "scale, active0, active1, warp, pullback, group, period, KOH"
    )


def _num(expr: sp.Expr) -> str:
    value = sp.N(expr, 20)
    return f"{float(value):.17g}"


def _emit_block(name: str, blocks: dict[str, sp.Expr], subs) -> list[str]:
    lines = [f"// {name}"]
    for key, expr in blocks.items():
        lines.append(
            f"inline constexpr double k_{name}_{key} = {_num(expr.subs(subs))};"
        )
    return lines


def reference_header() -> str:
    x0, x1, y0, y1 = sp.symbols("x0 x1 y0 y1", real=True)
    subs = {x0: X0, x1: X1, y0: Y0, y1: Y1}
    se = _radial_kernel(_se, x0, x1, y0, y1)
    matern = _radial_kernel(_matern, x0, x1, y0, y1)
    const_k = V_CONST + 0 * x0
    linear_k = LIN_W0 * (x0 - LIN_C0) * (y0 - LIN_C0) + LIN_W1 * (x1 - LIN_C1) * (
        y1 - LIN_C1
    )
    prod = se * matern
    added = se + matern
    scaled = SCALE * se
    active0 = _se(((x0 - y0) / L0) ** 2)
    active = _se(((x1 - y1) / L1) ** 2)
    wx0, wx1 = _warp(x0), _warp(x1)
    wy0, wy1 = _warp(y0), _warp(y1)
    warped = _radial_kernel(_se, wx0, wx1, wy0, wy1)
    a00, a01, a10, a11 = 1, sp.Rational(1, 2), 0, sp.Rational(3, 2)
    pulled = _radial_kernel(
        _se,
        a00 * x0 + a01 * x1,
        a10 * x0 + a11 * x1,
        a00 * y0 + a01 * y1,
        a10 * y0 + a11 * y1,
    )
    invariant = _reynolds(_se, x0, x1, y0, y1)
    period = _period(_se, x0, x1, y0, y1)
    hh = RHO**2 * se + matern
    lh = RHO * se

    chunks = [
        _emit_block("se", _blocks(se, x0, x1, y0, y1), subs),
        _emit_block("matern", _blocks(matern, x0, x1, y0, y1), subs),
        _emit_block("constant", _blocks(const_k, x0, x1, y0, y1), subs),
        _emit_block("linear", _blocks(linear_k, x0, x1, y0, y1), subs),
        _emit_block("product", _blocks(prod, x0, x1, y0, y1), subs),
        _emit_block("sum", _blocks(added, x0, x1, y0, y1), subs),
        _emit_block("scale", _blocks(scaled, x0, x1, y0, y1), subs),
        _emit_block("active0", _blocks(active0, x0, x1, y0, y1), subs),
        _emit_block("active", _blocks(active, x0, x1, y0, y1), subs),
        _emit_block("warp", _blocks(warped, x0, x1, y0, y1), subs),
        _emit_block("pullback", _blocks(pulled, x0, x1, y0, y1), subs),
        _emit_block("invariant", _blocks(invariant, x0, x1, y0, y1), subs),
        _emit_block("period", _blocks(period, x0, x1, y0, y1), subs),
        _emit_block("koh_lh", _blocks(lh, x0, x1, y0, y1), subs),
        _emit_block("koh_hh", _blocks(hh, x0, x1, y0, y1), subs),
    ]
    body = "\n".join(line for chunk in chunks for line in chunk)
    return (
        "// SPDX-License-Identifier: MIT\n"
        "// Generated by scripts/derive_composed_kernel_blocks.py.\n"
        "// Do not edit. Re-run the script with --write.\n"
        "#ifndef GPR_COMPOSED_KERNEL_REFERENCE_H_\n"
        "#define GPR_COMPOSED_KERNEL_REFERENCE_H_\n\n"
        "namespace gpr {\n"
        "namespace composed_kernel_reference {\n\n"
        f"{body}\n\n"
        "}  // namespace composed_kernel_reference\n"
        "}  // namespace gpr\n\n"
        "#endif  // GPR_COMPOSED_KERNEL_REFERENCE_H_\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    derive_rules()
    text = reference_header()
    if args.write:
        HEADER.write_text(text)
        print(f"wrote {HEADER}")
        return
    if not HEADER.exists() or HEADER.read_text() != text:
        raise SystemExit(
            "composed kernel reference is missing or stale; re-run with --write"
        )
    print("composed kernel reference matches the script")


if __name__ == "__main__":
    main()
