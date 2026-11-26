#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.
"""Generate gpr/derivatives/generated/RadialKernelJets.h.

A radial profile phi(s), s = r.r, r = q - c, defines a kernel
k(q, c) = sigma^2 phi(|q - c|^2) on descriptor coordinates q. A centre c with
energy weight w and gradient weight g contributes to the posterior mean

    m(q) = w k(q, c) + g . grad_c k(q, c) = sigma^2 [w phi - 2 phi' (g.r)].

Writing gr = g.r and phi^(n) = d^n phi / ds^n, its derivatives are

    grad m / sigma^2 = a r + b g,
    hess m / sigma^2 = a I + B r r^T + C (r g^T + g r^T),

    a = 2 w phi' - 4 phi'' gr,  b = -2 phi',
    B = 4 w phi'' - 8 phi''' gr,  C = -4 phi''.

The script proves both identities against sympy's own second derivative of
m in three dimensions, applies common-subexpression elimination to the five
coefficients of each profile, and prints them as Real-templated C++.

    python3 scripts/codegen/radial_kernel_jets.py           # rewrite header
    python3 scripts/codegen/radial_kernel_jets.py --check   # compare, exit 1

The committed header is the byte-for-byte output of one SymPy release: the
common-subexpression elimination and the printer vary between releases. The
script therefore runs only under PINNED_SYMPY_VERSION, the version pixi.lock
resolves (scripts/codegen/check_radial_kernel_jets_gate.py fails when the two
disagree). Under any other SymPy version, or without SymPy, it exits 77 (a
meson skip) before generating anything. Run it from the pixi environment, or
with that exact version installed, to regenerate the header.

    python3 scripts/codegen/radial_kernel_jets.py --print-pin
    python3 scripts/codegen/radial_kernel_jets.py --gate-only

--gate-only stops after the version gate (exit 0 when it passes). Only with
that flag, RADIAL_KERNEL_JETS_SYMPY_VERSION replaces the installed version
and the empty string stands for "not installed"; the gate test uses it to
exercise both paths without installing several SymPy releases.
"""

import argparse
import difflib
import importlib.metadata
import os
import pathlib
import sys

PINNED_SYMPY_VERSION = "1.14.0"
VERSION_OVERRIDE_ENV = "RADIAL_KERNEL_JETS_SYMPY_VERSION"
SKIP = 77


def installed_sympy_version(allow_override):
    """Installed SymPy version, or None; read from metadata, no import."""
    if allow_override and VERSION_OVERRIDE_ENV in os.environ:
        return os.environ[VERSION_OVERRIDE_ENV] or None
    try:
        return importlib.metadata.version("sympy")
    except importlib.metadata.PackageNotFoundError:
        return None


def require_pinned_sympy(allow_override=False):
    """Exit 77 unless exactly PINNED_SYMPY_VERSION is installed."""
    version = installed_sympy_version(allow_override)
    if version == PINNED_SYMPY_VERSION:
        return
    found = f"sympy {version}" if version else "no sympy"
    print(
        f"skipped: found {found}, the generated header is reproducible only "
        f"under sympy {PINNED_SYMPY_VERSION}"
    )
    sys.exit(SKIP)


if __name__ == "__main__":
    _early = argparse.ArgumentParser(add_help=False)
    _early.add_argument("--print-pin", action="store_true")
    _early.add_argument("--gate-only", action="store_true")
    _early_args, _ = _early.parse_known_args()
    if _early_args.print_pin:
        print(PINNED_SYMPY_VERSION)
        sys.exit(0)
    require_pinned_sympy(allow_override=_early_args.gate_only)
    if _early_args.gate_only:
        sys.exit(0)

try:
    import sympy as sp
    from sympy.printing.cxx import CXX17CodePrinter
except ImportError:  # pragma: no cover - the gate above already skipped
    print("skipped: sympy is not importable")
    sys.exit(SKIP)

ROOT = pathlib.Path(__file__).resolve().parents[2]
TARGET = ROOT / "gpr" / "derivatives" / "generated" / "RadialKernelJets.h"

s = sp.Symbol("s", nonnegative=True)
RHO = sp.Symbol("rho", positive=True)
w, gr = sp.symbols("energy_weight gradient_residual_dot", real=True)
rho = sp.sqrt(s)
SQRT3, SQRT5 = sp.Symbol("kSqrt3"), sp.Symbol("kSqrt5")

PROFILES = {
    # exp(-s) is the descriptor SE of the HS-SVD dual posterior.
    "SquaredExponential": sp.exp(-s),
    "Matern32": (1 + sp.sqrt(3) * rho) * sp.exp(-sp.sqrt(3) * rho),
    "Matern52": (1 + sp.sqrt(5) * rho + sp.Rational(5, 3) * s)
    * sp.exp(-sp.sqrt(5) * rho),
}

OUTPUTS = (
    "value",
    "gradient_residual",
    "gradient_weight",
    "hessian_residual",
    "hessian_cross",
)


def coefficients(phi):
    d1, d2, d3 = (sp.diff(phi, s, order) for order in (1, 2, 3))
    return (
        w * phi - 2 * d1 * gr,
        2 * w * d1 - 4 * d2 * gr,
        -2 * d1,
        4 * w * d2 - 8 * d3 * gr,
        -4 * d2,
    )


def prove(name, phi):
    """Check the gradient and Hessian identities on a generic 3-vector."""
    q = sp.Matrix(sp.symbols("q0:3", real=True))
    c = sp.Matrix(sp.symbols("c0:3", real=True))
    g = sp.Matrix(sp.symbols("g0:3", real=True))
    r = q - c
    ss = (r.T * r)[0]
    grv = (g.T * r)[0]
    mean = w * phi.subs(s, ss) - 2 * sp.diff(phi, s).subs(s, ss) * grv
    sub = {s: ss, gr: grv}
    _, a, b, B, C = (expr.subs(sub) for expr in coefficients(phi))
    gradient = sp.Matrix([sp.diff(mean, x) for x in q])
    hessian = sp.Matrix(3, 3, lambda i, j: sp.diff(mean, q[i], q[j]))
    claimed_gradient = a * r + b * g
    claimed_hessian = a * sp.eye(3) + B * r * r.T + C * (r * g.T + g * r.T)
    # A rational point off every centre keeps sqrt(s) away from its branch.
    point = {
        **dict(zip(q, (sp.Rational(3, 7), sp.Rational(-2, 5), sp.Rational(1, 3)))),
        **dict(zip(c, (sp.Rational(-1, 9), sp.Rational(1, 4), sp.Rational(-3, 8)))),
        **dict(zip(g, (sp.Rational(5, 6), sp.Rational(-7, 10), sp.Rational(2, 9)))),
        w: sp.Rational(-4, 11),
    }
    for exact, claimed in ((gradient, claimed_gradient), (hessian, claimed_hessian)):
        residual = (exact - claimed).subs(point)
        for entry in residual:
            if sp.nsimplify(sp.simplify(entry)) != 0:
                raise SystemExit(f"{name}: derivative identity fails: {entry}")


class Printer(CXX17CodePrinter):
    """Unqualified exp/sqrt for ADL on Real; integer powers as products."""

    def _print_exp(self, expr):
        return f"exp({self._print(expr.args[0])})"

    def _print_Pow(self, expr):
        base, exponent = expr.as_base_exp()
        if exponent.is_Integer:
            n = int(exponent)
            text = self.parenthesize(base, sp.printing.precedence.PRECEDENCE["Mul"])
            product = "*".join([text] * abs(n))
            return f"({product})" if n > 0 else f"(1.0/({product}))"
        raise ValueError(f"non-integer power in generated code: {expr}")

    def _print_Rational(self, expr):
        return f"({expr.p}.0/{expr.q}.0)"

    def _print_Integer(self, expr):
        return f"{int(expr)}.0"


def emit(name, phi):
    # Matern profiles are rational in rho = sqrt(s) times one exponential.
    radial = phi.has(sp.sqrt(s))
    exprs = [
        sp.expand(
            sp.powsimp(sp.expand(e.subs(s, RHO**2)), force=True) if radial else e
        ).subs({sp.sqrt(3): SQRT3, sp.sqrt(5): SQRT5})
        for e in coefficients(phi)
    ]
    uses_rho = any(e.has(RHO) for e in exprs)
    temps, reduced = sp.cse(
        exprs, symbols=sp.numbered_symbols("t"), optimizations="basic"
    )
    printer = Printer()
    ops = (
        sum(sp.count_ops(v) for _, v in temps)
        + sum(sp.count_ops(e) for e in reduced)
        + (1 if uses_rho else 0)
    )
    lines = [
        f"/// {name}: phi(s) = {sp.sstr(phi)}.",
        f"/// sympy.count_ops after cse: {ops}.",
        "template <typename Real>",
        f"RadialTerms<Real> {name[0].lower() + name[1:]}Terms(",
        "    const Real& s, const Real& energy_weight,",
        "    const Real& gradient_residual_dot)",
        "{",
        "    using std::exp;",
        "    using std::sqrt;",
        "    RadialTerms<Real> out;",
    ]
    if uses_rho:
        lines.append("    const Real rho = sqrt(s);")
    for symbol, value in temps:
        lines.append(f"    const Real {symbol} = {printer.doprint(value)};")
    for field, value in zip(OUTPUTS, reduced):
        lines.append(f"    out.{field} = {printer.doprint(value)};")
    lines += ["    return out;", "}", ""]
    return "\n".join(lines), ops


def render():
    blocks, counts = [], {}
    for name, phi in PROFILES.items():
        prove(name, phi)
        text, ops = emit(name, phi)
        blocks.append(text)
        counts[name] = ops
    header = f"""// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Generated by scripts/codegen/radial_kernel_jets.py; do not edit.
// The generator proves the identities below with sympy before printing.

#ifndef GPR_DERIVATIVES_GENERATED_RADIALKERNELJETS_H_
#define GPR_DERIVATIVES_GENERATED_RADIALKERNELJETS_H_

#include <cmath>

namespace gpr::derivatives::generated {{

// clang-format off

inline constexpr double kSqrt3 = 1.7320508075688772935274463415059;
inline constexpr double kSqrt5 = 2.2360679774997896964091736687313;

/// Per-centre coefficients of m = w phi - 2 phi' (g.r), over sigma^2:
/// grad m = gradient_residual r + gradient_weight g and
/// hess m = gradient_residual I + hessian_residual r r^T
///          + hessian_cross (r g^T + g r^T).
template <typename Real>
struct RadialTerms {{
    Real value{{}};
    Real gradient_residual{{}};
    Real gradient_weight{{}};
    Real hessian_residual{{}};
    Real hessian_cross{{}};
}};

inline constexpr int kSquaredExponentialCountOps = {counts["SquaredExponential"]};
inline constexpr int kMatern32CountOps = {counts["Matern32"]};
inline constexpr int kMatern52CountOps = {counts["Matern52"]};

"""
    footer = """// clang-format on

}  // namespace gpr::derivatives::generated

#endif  // GPR_DERIVATIVES_GENERATED_RADIALKERNELJETS_H_
"""
    return header + "\n".join(blocks) + footer


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = render()
    if args.check:
        current = TARGET.read_text() if TARGET.exists() else ""
        if current != text:
            sys.stdout.writelines(
                difflib.unified_diff(
                    current.splitlines(True),
                    text.splitlines(True),
                    str(TARGET),
                    "generated",
                )
            )
            return 1
        print(f"{TARGET.relative_to(ROOT)} matches the generator")
        return 0
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(text)
    print(f"wrote {TARGET.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
