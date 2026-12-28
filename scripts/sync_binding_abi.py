#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Generate binding ABI pins from the public C header."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HEADER = ROOT / "gpr" / "capi" / "gpridge_c.h"
TARGETS = (
    (
        ROOT / "fortran" / "gpridge.f90",
        r"(?m)^(\s*integer\(c_int\), parameter, public :: GPR_C_ABI_MAJOR = )\d+"
        r"(\n\s*integer\(c_int\), parameter, public :: GPR_C_ABI_MINOR = )\d+",
        r"\g<1>{major}\g<2>{minor}",
    ),
    (
        ROOT / "r" / "gpridge" / "R" / "gpridge.R",
        r"(?m)^(\s*GPR_C_ABI_MAJOR\s*=\s*)\d+L,(\n\s*GPR_C_ABI_MINOR\s*=\s*)\d+L,",
        r"\g<1>{major}L,\g<2>{minor}L,",
    ),
    (
        ROOT / "julia" / "GPRidge.jl" / "src" / "capi.jl",
        r"(?m)^const GPR_C_ABI_MAJOR\s*=\s*\d+\nconst GPR_C_ABI_MINOR\s*=\s*\d+",
        "const GPR_C_ABI_MAJOR = {major}\nconst GPR_C_ABI_MINOR = {minor}",
    ),
)


def header_abi() -> tuple[int, int]:
    text = HEADER.read_text(encoding="utf-8")
    major = re.search(r"(?m)^#define GPR_C_ABI_MAJOR\s+(\d+)\s*$", text)
    minor = re.search(r"(?m)^#define GPR_C_ABI_MINOR\s+(\d+)\s*$", text)
    if major is None or minor is None:
        raise RuntimeError("public C header does not define its ABI version")
    return int(major.group(1)), int(minor.group(1))


def generated_text(path: Path, pattern: str, replacement: str) -> str:
    major, minor = header_abi()
    text = path.read_text(encoding="utf-8")
    updated, count = re.subn(
        pattern, replacement.format(major=major, minor=minor), text, count=1
    )
    if count != 1:
        raise RuntimeError(f"could not locate ABI pins in {path.relative_to(ROOT)}")
    return updated


# Current-ABI prose. Historical feature tags (the release that introduced
# a symbol) stay at the version written next to that symbol.
PROSE = (
    (
        ROOT / "r" / "gpridge" / "R" / "gpridge.R",
        r"cover C ABI \d+\.\d+",
        "cover C ABI {major}.{minor}",
    ),
    (
        ROOT / "r" / "gpridge" / "man" / "gpridge-package.Rd",
        r"cover C ABI \d+\.\d+",
        "cover C ABI {major}.{minor}",
    ),
    (
        ROOT / "r" / "gpridge" / "man" / "capi_parity.Rd",
        r"ABI \d+\.\d+",
        "ABI {major}.{minor}",
    ),
)


def generated_prose(path: Path, pattern: str, replacement: str) -> str:
    major, minor = header_abi()
    text = path.read_text(encoding="utf-8")
    updated, count = re.subn(
        pattern, replacement.format(major=major, minor=minor), text
    )
    if count < 1:
        raise RuntimeError(f"could not locate ABI prose in {path.relative_to(ROOT)}")
    return updated


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write", action="store_true", help="update generated binding pins"
    )
    args = parser.parse_args()
    stale: list[Path] = []
    for path, pattern, replacement in TARGETS:
        updated = generated_text(path, pattern, replacement)
        if updated == path.read_text(encoding="utf-8"):
            continue
        stale.append(path)
        if args.write:
            path.write_text(updated, encoding="utf-8")
    for path, pattern, replacement in PROSE:
        updated = generated_prose(path, pattern, replacement)
        if updated == path.read_text(encoding="utf-8"):
            continue
        stale.append(path)
        if args.write:
            path.write_text(updated, encoding="utf-8")
    if stale and not args.write:
        for path in stale:
            print(f"stale generated ABI pin: {path.relative_to(ROOT)}")
        print("run scripts/sync_binding_abi.py --write")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
