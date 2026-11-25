#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.12"]
# ///
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Closed-form Hessian of a radial-kernel posterior mean with gradient data.

One training point at chart coordinate z contributes, at query q, with
d = q - z and r = |d|,

    m(q) = w k(r) + c . grad_z k(r) = w k(r) - f1 (c . d),

where w is the energy weight, c the chart image of the gradient weight, and

    f1 = k'(r) / r,   f2 = f1'(r) / r,   f3 = f2'(r) / r.

Then grad m = (w f1 - f2 (c.d)) d - f1 c and

    H = a I + B d d^T + C (c d^T + d c^T),
    a = w f1 - f2 (c.d),   B = w f2 - f3 (c.d),   C = -f2,

so H v = a v + B (d.v) d + C ((d.v) c + (c.v) d): two dot products and three
axpys per training point, never a dense chart-sized matrix.

The script proves, per profile (SE, Matern 3/2, Matern 5/2):

1. the identity above against direct differentiation at exact points;
2. which of f1, f2, r f3 are bounded at r = 0;
3. the Hessian at a training centre: Matern 5/2 has the limit w f1(0) I in
   every direction; Matern 3/2 with a gradient weight has none;
4. the inverse-distance descriptor Hessian used by Sexpat pair blocks.

It also writes the reference values used by the C++ tests
(tests/gpr/covariance_functions/radial_mean_hessian_reference.h); --check
regenerates them and fails on any difference.
"""

from __future__ import annotations

if not __debug__:
    raise SystemExit(
        "Mathematical verification requires assertions; omit -O and PYTHONOPTIMIZE."
    )

import argparse
import pathlib
import sys

import sympy as sp

R = sp.symbols("r", positive=True)
DIGITS = 30
ROOT = pathlib.Path(__file__).resolve().parents[1]
HEADER = (
    ROOT / "tests" / "gpr" / "covariance_functions" / "radial_mean_hessian_reference.h"
)


def profile(name: str, variance, length):
    if name == "se":
        return variance * sp.exp(-(R**2) / (2 * length**2))
    if name == "m32":
        a = sp.sqrt(3) / length
        return variance * (1 + a * R) * sp.exp(-a * R)
    if name == "m52":
        a = sp.sqrt(5) / length
        return variance * (1 + a * R + a**2 * R**2 / 3) * sp.exp(-a * R)
    raise ValueError(name)


def factors(k):
    f1 = sp.simplify(sp.diff(k, R) / R)
    f2 = sp.simplify(sp.diff(f1, R) / R)
    f3 = sp.simplify(sp.diff(f2, R) / R)
    return f1, f2, f3


def radial_term(k, d, w, c, wrt=None):
    """w k(|d|) + c . grad_z k(|q - z|) for d = q - z; grad_q = grad_d."""
    r = sp.sqrt(sum(x**2 for x in d))
    kd = k.subs(R, r)
    grad_d = sp.Matrix([sp.diff(kd, x) for x in (wrt or d)])
    return w * kd - (c.T * grad_d)[0]


def structured_hessian(f1, f2, f3, d, w, c):
    r = sp.sqrt((d.T * d)[0])
    cd = (c.T * d)[0]
    sub = {R: r}
    a = w * f1.subs(sub) - f2.subs(sub) * cd
    b = w * f2.subs(sub) - f3.subs(sub) * cd
    cc = -f2.subs(sub)
    n = d.shape[0]
    return a * sp.eye(n) + b * d * d.T + cc * (c * d.T + d * c.T)


def assert_zero(expression, what: str) -> None:
    value = sp.N(expression, 60)
    assert abs(value) < sp.Float(10) ** -45, (what, value)


def prove_identity(name: str) -> None:
    variance, length = sp.Rational(17, 10), sp.Rational(4, 5)
    k = profile(name, variance, length)
    f1, f2, f3 = factors(k)
    ds = sp.symbols("d0:3", real=True)
    d = sp.Matrix(ds)
    w = sp.Rational(3, 7)
    c = sp.Matrix([sp.Rational(-2, 5), sp.Rational(1, 3), sp.Rational(5, 4)])
    m = radial_term(k, ds, w, c)
    direct = sp.hessian(m, ds)
    structured = structured_hessian(f1, f2, f3, d, w, c)
    for point in (
        (sp.Rational(1, 5), sp.Rational(-1, 10), sp.Rational(3, 10)),
        (sp.Rational(-7, 11), sp.Rational(2, 9), sp.Rational(1, 13)),
        (sp.Rational(1, 1000), sp.Rational(-1, 700), sp.Rational(1, 900)),
    ):
        sub = dict(zip(ds, point))
        for i in range(3):
            for j in range(3):
                assert_zero(
                    (direct[i, j] - structured[i, j]).subs(sub),
                    f"{name} Hessian identity ({i},{j}) at {point}",
                )


def prove_centre_behaviour() -> dict[str, sp.Expr]:
    """Bounded factors at r = 0 and the Hessian limit at a training centre."""
    variance, length = sp.Symbol("s2", positive=True), sp.Symbol("l", positive=True)
    limits = {}
    for name in ("se", "m32", "m52"):
        f1, f2, f3 = factors(profile(name, variance, length))
        limits[name] = (
            sp.limit(f1, R, 0, "+"),
            sp.limit(f2, R, 0, "+"),
            sp.limit(R * f3, R, 0, "+"),
        )
    # SE: all three bounded. Matern 5/2: f1, f2 bounded, f3 ~ 1/r but r f3
    # bounded, so f3 (c.d) d d^T = O(r^2) vanishes. Matern 3/2: f2 ~ 1/r.
    assert all(v.is_finite for v in limits["se"])
    assert limits["m52"][0].is_finite and limits["m52"][1].is_finite
    assert limits["m52"][2].is_finite and limits["m52"][2] != 0
    assert limits["m32"][1] in (sp.oo, -sp.oo)

    t = sp.Symbol("t", positive=True)
    w = sp.Rational(3, 7)
    c = sp.Matrix([sp.Rational(-2, 5), sp.Rational(1, 3), sp.Rational(5, 4)])
    units = [
        sp.Matrix([1, 0, 0]),
        sp.Matrix([0, 1, 0]),
        sp.Matrix([1, 1, 1]) / sp.sqrt(3),
        sp.Matrix([2, -1, 2]) / 3,
    ]
    numeric = {
        sp.Symbol("s2", positive=True): sp.Rational(17, 10),
        sp.Symbol("l", positive=True): sp.Rational(4, 5),
    }
    centre = {}
    for name in ("m32", "m52"):
        f1, f2, f3 = factors(profile(name, variance, length).subs(numeric))
        seen = []
        for u in units:
            h = structured_hessian(f1, f2, f3, t * u, w, c)
            seen.append(h.applyfunc(lambda e: sp.limit(e, t, 0, "+")))
        same = all(sp.simplify(s - seen[0]) == sp.zeros(3, 3) for s in seen)
        centre[name] = (same, seen[0])
    m52_same, m52_limit = centre["m52"]
    assert m52_same, "Matern 5/2 centre limit must not depend on direction"
    f1_0 = limits["m52"][0].subs(numeric)
    assert sp.simplify(m52_limit - w * f1_0 * sp.eye(3)) == sp.zeros(3, 3)
    assert not centre["m32"][0], "Matern 3/2 centre limit must be directional"
    return {name: limits[name] for name in limits}


def prove_inverse_distance_pair() -> None:
    """Pair Hessian of q = 1/|x_a - x_b| as used by the Sexpat pair blocks."""
    xs = sp.symbols("x0:3", real=True)
    x = sp.Matrix(xs)
    r = sp.sqrt((x.T * x)[0])
    q = 1 / r
    grad = sp.Matrix([sp.diff(q, s) for s in xs])
    hess = sp.hessian(q, xs)
    # grad q = -x / r^3, hess q = 3 x x^T / r^5 - I / r^3: rank-one plus
    # identity, so pair blocks are 3x3 and act on x_a - x_b only.
    assert sp.simplify(grad + x / r**3) == sp.zeros(3, 1)
    assert sp.simplify(hess - (3 * x * x.T / r**5 - sp.eye(3) / r**3)) == sp.zeros(3, 3)


# Fixed problem for the C++ reference: identity chart in three dimensions.
TRAIN = [
    (sp.Rational(1, 2), sp.Rational(-1, 4), sp.Rational(1, 5)),
    (sp.Rational(-3, 10), sp.Rational(2, 5), sp.Rational(-1, 10)),
    (sp.Rational(1, 10), sp.Rational(3, 10), sp.Rational(7, 10)),
]
ENERGY_WEIGHTS = [sp.Rational(3, 7), sp.Rational(-5, 9), sp.Rational(2, 3)]
GRADIENT_WEIGHTS = [
    (sp.Rational(-2, 5), sp.Rational(1, 3), sp.Rational(5, 4)),
    (sp.Rational(1, 6), sp.Rational(-3, 8), sp.Rational(2, 7)),
    (sp.Rational(4, 9), sp.Rational(1, 11), sp.Rational(-1, 2)),
]
QUERY = (sp.Rational(1, 5), sp.Rational(-1, 10), sp.Rational(3, 10))
DIRECTION = (sp.Rational(3, 5), sp.Rational(-4, 5), sp.Rational(1, 2))
VARIANCE = sp.Rational(17, 10)
LENGTH = sp.Rational(4, 5)


def reference_hessian(name: str, query) -> sp.Matrix:
    """Direct differentiation of the full mean; centre terms by their limit."""
    k = profile(name, VARIANCE, LENGTH)
    f1, _, _ = factors(k)
    qs = sp.symbols("q0:3", real=True)
    total = sp.zeros(3, 3)
    for z, w, g in zip(TRAIN, ENERGY_WEIGHTS, GRADIENT_WEIGHTS):
        if tuple(query) == tuple(z):
            total += w * sp.limit(f1, R, 0, "+") * sp.eye(3)
            continue
        d = [qs[i] - z[i] for i in range(3)]
        m = radial_term(k, d, w, sp.Matrix(g), wrt=qs)
        total += sp.hessian(m, qs).subs(dict(zip(qs, query)))
    return total


def emit_header() -> str:
    cases = [
        ("se", QUERY, "query"),
        ("m52", QUERY, "query"),
        ("se", TRAIN[0], "centre"),
        ("m52", TRAIN[0], "centre"),
    ]
    lines = [
        "// SPDX-License-Identifier: MIT",
        "// Copyright (c) gpridge developers",
        "// See LICENSE for details.",
        "",
        "// Generated by scripts/derive_radial_mean_hessian.py; do not edit.",
        "// Posterior-mean Hessians of a three-point energy+gradient expansion on",
        f"// the identity chart, differentiated directly by SymPy at {DIGITS} digits.",
        "",
        "#ifndef GPR_TESTS_RADIAL_MEAN_HESSIAN_REFERENCE_H_",
        "#define GPR_TESTS_RADIAL_MEAN_HESSIAN_REFERENCE_H_",
        "",
        "#include <array>",
        "",
        "namespace radial_mean_hessian_reference {",
        "",
        "// clang-format off",
        "inline constexpr double kVariance = 1.7;",
        "inline constexpr double kLength = 0.8;",
    ]

    def fmt(x) -> str:
        return str(sp.N(x, DIGITS))

    def array(name, values) -> None:
        body = ", ".join(fmt(v) for v in values)
        lines.append(
            f"inline constexpr std::array<double, {len(values)}> {name}{{{body}}};"
        )

    array("kTraining", [v for z in TRAIN for v in z])
    array("kEnergyWeights", ENERGY_WEIGHTS)
    array("kGradientWeights", [v for g in GRADIENT_WEIGHTS for v in g])
    array("kQuery", list(QUERY))
    array("kDirection", list(DIRECTION))
    for name, query, label in cases:
        h = reference_hessian(name, query)
        array(
            f"k_{name}_{label}_hessian", [h[i, j] for i in range(3) for j in range(3)]
        )
    lines += [
        "// clang-format on",
        "",
        "}  // namespace radial_mean_hessian_reference",
        "",
        "#endif  // GPR_TESTS_RADIAL_MEAN_HESSIAN_REFERENCE_H_",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="verify the checked-in reference header"
    )
    args = parser.parse_args()
    for name in ("se", "m32", "m52"):
        prove_identity(name)
    limits = prove_centre_behaviour()
    prove_inverse_distance_pair()
    for name, (f1, f2, rf3) in limits.items():
        print(f"{name}: f1(0)={f1}  f2(0)={f2}  (r f3)(0)={rf3}")
    header = emit_header()
    if args.check:
        current = HEADER.read_text() if HEADER.exists() else ""
        if current != header:
            print(f"{HEADER} is stale; rerun without --check", file=sys.stderr)
            return 1
        print("reference header matches")
        return 0
    HEADER.write_text(header)
    print(f"wrote {HEADER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
