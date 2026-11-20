#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Exported prior-algebra symbol caller enforcement.

Parses gpr/capi/gpr_optim_c.h for every exported function of the prior
algebra families (``gpr_kernel_*``, ``gpr_prior_*``, ``gpr_koh_*``,
``gpr_committee_*`` and ``gpr_model_set_prior*``) and verifies that each
language binding (C, Python, Rust, R, Julia, Fortran) has at least one direct
test caller for it. A caller is an occurrence of the C symbol or
its binding-level slug in the binding's test sources; the tests themselves
check numeric results against the C++ reference implementation.

Exits nonzero and prints every (symbol, binding) pair without a caller.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "gpr" / "capi" / "gpr_optim_c.h"

BINDINGS: dict[str, list[str]] = {
    "c": ["tests/gpr/capi/*.c", "tests/gpr/capi/*.cpp"],
    "python": ["python/tests/*.py"],
    "rust": ["rust/gpr_optim-sys/tests/*.rs"],
    "r": ["r/gpridge/tests/**/*.R"],
    "julia": ["julia/GPRidge.jl/test/*.jl"],
    "fortran": ["tests/fortran/*.f90"],
}

FAMILIES = ("gpr_kernel_", "gpr_prior_", "gpr_koh_", "gpr_committee_")

# Binding-level spellings that the slug rules do not produce: method calls
# (".sum" in Python and Rust, "%get_rho" in Fortran) and wrapper names.
SPELLINGS: dict[str, tuple[str, ...]] = {
    "gpr_kernel_squared_exponential": ("kernel_se",),
    "gpr_kernel_sum": (".sum",),
    "gpr_kernel_product": (".product",),
    "gpr_kernel_scale": (".scale",),
    "gpr_kernel_warp": (".warp", "warp_raw", "warp_identity"),
    "gpr_kernel_change_of_variables": (
        "change_of_variables_raw",
        "change_of_variables_identity",
    ),
    "gpr_koh_fit_checked": (".fit", ".fit_scalar", "%fit"),
    "gpr_koh_fit_surface_checked": (
        ".fit_surface",
        ".fit_surface_scalar",
        "%fit_surface",
    ),
    "gpr_koh_get_rho": (".rho", "koh_rho", "%get_rho"),
    "gpr_committee_add_model": (".add_expert",),
    "gpr_model_set_prior": (".set_prior", "%set_prior", ".apply"),
    "gpr_model_set_prior_merge": (
        "apply_prior_merge",
        ".set_prior_merge",
        "%set_prior_merge",
    ),
    "gpr_prior_merge_experts_checked": ("product_of_experts", "committee_machine"),
    "gpr_kernel_destroy": ("%release", "gc()"),
    "gpr_prior_destroy": ("%release", "gc()"),
    "gpr_koh_destroy": ("%release", "gc()"),
    "gpr_committee_destroy": ("%release", "gc()"),
}


def exported_algebra_symbols() -> list[str]:
    text = HEADER.read_text(encoding="utf-8")
    nc = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    nc = re.sub(r"//[^\n]*", "", nc)
    return sorted(
        set(
            re.findall(
                r"^(?:const\s+)?[A-Za-z_][\w\s\*]*?\b"
                r"((?:gpr_kernel|gpr_prior|gpr_koh|gpr_committee|gpr_model_set_prior)"
                r"\w*)\s*\(",
                nc,
                re.MULTILINE,
            )
        )
    )


def slug_aliases(symbol: str) -> list[str]:
    """Accepted caller spellings for one exported C symbol."""
    aliases = {symbol}
    slug = symbol.removeprefix("gpr_").removesuffix("_checked")
    aliases.add(slug)
    for family in FAMILIES:
        tail = slug.removeprefix(family.removeprefix("gpr_"))
        if tail != slug and len(tail) >= 6:
            aliases.add(tail)
    aliases.update(SPELLINGS.get(symbol, ()))
    return sorted(aliases)


def binding_sources(patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(ROOT.glob(pattern)))
    return files


def main() -> int:
    symbols = exported_algebra_symbols()
    if not symbols:
        print(f"error: no prior algebra symbols parsed from {HEADER}", file=sys.stderr)
        return 2

    texts: dict[str, str] = {}
    for binding, patterns in BINDINGS.items():
        files = binding_sources(patterns)
        if not files:
            print(
                f"error: no test sources found for binding {binding!r} ({patterns})",
                file=sys.stderr,
            )
            return 2
        texts[binding] = "\n".join(
            path.read_text(encoding="utf-8", errors="replace") for path in files
        )

    missing: list[tuple[str, str]] = []
    table_rows: list[str] = []
    header = f"{'symbol':<46}" + "".join(f"{b:>8}" for b in BINDINGS)
    table_rows.append(header)
    table_rows.append("-" * len(header))
    for symbol in symbols:
        marks = []
        for binding, text in texts.items():
            # The alias may end an identifier (gpridge_prior_mean_constant in
            # R) but not continue into a longer one, so gpr_model_set_prior
            # is not met by gpr_model_set_prior_merge.
            hit = any(
                re.search(re.escape(alias) + r"(?![A-Za-z0-9_])", text)
                for alias in slug_aliases(symbol)
            )
            marks.append("yes" if hit else "NO")
            if not hit:
                missing.append((symbol, binding))
        table_rows.append(f"{symbol:<46}" + "".join(f"{m:>8}" for m in marks))

    print("\n".join(table_rows))
    if missing:
        print("\nmissing direct test callers:", file=sys.stderr)
        for symbol, binding in missing:
            print(f"  {symbol} x {binding}", file=sys.stderr)
        return 1
    print(f"\nall {len(symbols)} prior algebra symbols have callers in every binding")
    return 0


if __name__ == "__main__":
    sys.exit(main())
