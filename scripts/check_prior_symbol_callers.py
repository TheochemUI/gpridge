#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Exported prior-algebra symbol caller enforcement.

Parses gpr/capi/gpr_optim_c.h for every exported ``gpr_prior_*`` function and
verifies that each language binding (C, Python, Rust, R, Julia) has at least
one direct test caller for it. A caller is an occurrence of the C symbol or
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
}


def exported_prior_symbols() -> list[str]:
    text = HEADER.read_text(encoding="utf-8")
    nc = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    nc = re.sub(r"//[^\n]*", "", nc)
    return sorted(
        set(
            re.findall(
                r"^(?:const\s+)?[A-Za-z_][\w\s\*]*?\b(gpr_prior_\w+)\s*\(",
                nc,
                re.MULTILINE,
            )
        )
    )


def slug_aliases(symbol: str) -> list[str]:
    """Accepted caller spellings for one exported C symbol."""
    aliases = {symbol}
    slug = symbol.removeprefix("gpr_prior_")
    slug = slug.removesuffix("_checked")
    if len(slug) >= 6:
        aliases.add(slug)
    if symbol == "gpr_prior_evaluations":
        aliases.add("prior_evaluations")
    return sorted(aliases)


def binding_sources(patterns: list[str]) -> list[Path]:
    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(ROOT.glob(pattern)))
    return files


def main() -> int:
    symbols = exported_prior_symbols()
    if not symbols:
        print(f"error: no gpr_prior_* symbols parsed from {HEADER}", file=sys.stderr)
        return 2

    texts: dict[str, str] = {}
    for binding, patterns in BINDINGS.items():
        files = binding_sources(patterns)
        if not files:
            print(
                f"error: no test sources found for binding {binding!r} "
                f"({patterns})",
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
            # Substring match: binding callers spell the slug inside snake_case
            # identifiers (prior_mean_constant in R/Julia), so word boundaries
            # would miss them (underscore is a word character).
            hit = any(alias in text for alias in slug_aliases(symbol))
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
    print(f"\nall {len(symbols)} gpr_prior_* symbols have callers in every binding")
    return 0


if __name__ == "__main__":
    sys.exit(main())
