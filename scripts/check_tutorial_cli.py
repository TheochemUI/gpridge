#!/usr/bin/env python3
"""Fail when a tutorial shell block names a flag the driver does not have.

Blocks that invoke gprn are checked against docs/cli_reference.md.
Blocks that invoke gprd are checked against docs/cli_reference_gprd.md.
A flag is the token after the double dash, up to whitespace.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCK = re.compile(
    r"^[ \t]*#\+begin_src[ \t]+(?:bash|sh)\b[^\n]*\n(.*?)^[ \t]*#\+end_src",
    re.S | re.M | re.I,
)
FLAG = re.compile(r"--[A-Za-z][\w-]*")
PAGES = (
    ("gprn", ROOT / "docs" / "orgmode" / "tutorials" / "uma_band.org",
     ROOT / "docs" / "cli_reference.md"),
    ("gprd", ROOT / "docs" / "orgmode" / "tutorials" / "uma_dimer.org",
     ROOT / "docs" / "cli_reference_gprd.md"),
)


def flags_of(page: Path) -> set[str]:
    return set(FLAG.findall(page.read_text()))


def main() -> int:
    errors = []
    for driver, tutorial, reference in PAGES:
        known = flags_of(reference)
        for body in BLOCK.findall(tutorial.read_text()):
            if driver not in body:
                continue
            for flag in FLAG.findall(body):
                if flag not in known:
                    errors.append(
                        f"{tutorial.name}: {flag} is not in {reference.name}"
                    )
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("tutorial shell flags match the CLI reference pages")
    return 0


if __name__ == "__main__":
    sys.exit(main())
