#!/usr/bin/env python3
"""Fail if leftover top-level copies of gpr/<module> exist.

Meson and CMake compile gpr/auxiliary, gpr/dimer, gpr/optimization, and
the other gpr/<module> trees. A twin directory at the repo root is
unbuilt. Quoted includes from files outside gpr/ resolve against -I. and
can pick the stale header (InternalCoordinates without the Baker chart,
capi defaults that still use combineParameters).

Usage::

    python3 scripts/check_single_source_tree.py
"""

from __future__ import annotations

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Modules whose only living tree is gpr/<name>/. backend/, data_types/,
# managers/, and structures/ live at the repo root and have no gpr/ twin.
GPR_ONLY_MODULES = (
    "auxiliary",
    "capi",
    "covariance_functions",
    "dimer",
    "irc",
    "linalg",
    "ml",
    "neb",
    "observation_models",
    "optimization",
    "potentials",
    "prior",
)


def leftovers() -> list[str]:
    found = []
    for name in GPR_ONLY_MODULES:
        path = os.path.join(REPO, name)
        if os.path.isdir(path):
            found.append(name)
    return found


def main() -> int:
    os.chdir(REPO)
    found = leftovers()
    if found:
        print(
            "Stale leftover directories duplicate gpr/<module>/. "
            "Meson and CMake compile gpr/ only. Delete the top-level copies:",
            file=sys.stderr,
        )
        for name in found:
            print(f"  {name}/  (live tree is gpr/{name}/)", file=sys.stderr)
        return 1
    print(
        "single source tree OK: no leftover twins of "
        f"{len(GPR_ONLY_MODULES)} gpr/ modules"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
