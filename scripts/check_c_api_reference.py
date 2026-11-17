#!/usr/bin/env python3
"""Fail when a function of the C API is missing from its reference page.

abi/gpr_optim_c.symbols lists every exported function and is checked
against the header by scripts/check_c_abi.py. docs/orgmode/reference/
bindings/c.org must name each one, so a function added to the ABI cannot
reach a release without a line in the C reference.

The check reads two text files and needs only the standard library.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYMBOLS = ROOT / "abi" / "gpr_optim_c.symbols"
PAGE = ROOT / "docs" / "orgmode" / "reference" / "bindings" / "c.org"


def symbols() -> list[str]:
    names = []
    for line in SYMBOLS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("abi "):
            continue
        names.append(line)
    return names


def main() -> int:
    page = PAGE.read_text(encoding="utf-8")
    missing = [
        name
        for name in symbols()
        if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", page)
    ]
    if missing:
        print(f"{PAGE.relative_to(ROOT)} does not name {len(missing)} function(s):")
        for name in missing:
            print(f"  {name}")
        return 1
    print(f"C reference names all {len(symbols())} functions of {SYMBOLS.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
