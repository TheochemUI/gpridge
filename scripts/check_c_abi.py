#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the C API against its recorded symbol list.

The list (abi/gpr_optim_c.symbols) is the ABI record: its first line names
the ABI version, the rest the exported functions. The check fails when

- the header declares a function the list does not record, or the list
  records one the header no longer declares (an addition must be recorded
  with a minor bump, a removal is a major break);
- the version line disagrees with GPR_C_ABI_MAJOR / GPR_C_ABI_MINOR;
- the library does not define a recorded function with C linkage.

Usage: check_c_abi.py HEADER SYMBOLS LIBRARY [NM]
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

DECLARATION = re.compile(
    r"^(?:const\s+)?[A-Za-z_][\w\s\*]*?\b(gpr_\w+)\s*\(", re.MULTILINE
)


def header_functions(text: str) -> set[str]:
    # Comments may contain example calls; drop them before matching.
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return set(DECLARATION.findall(text))


def header_version(text: str) -> tuple[int, int]:
    major = re.search(r"#define\s+GPR_C_ABI_MAJOR\s+(\d+)", text)
    minor = re.search(r"#define\s+GPR_C_ABI_MINOR\s+(\d+)", text)
    if not major or not minor:
        raise SystemExit("header does not define GPR_C_ABI_MAJOR/MINOR")
    return int(major.group(1)), int(minor.group(1))


def recorded(path: Path) -> tuple[tuple[int, int], set[str]]:
    lines = [line.strip() for line in path.read_text().splitlines()]
    lines = [line for line in lines if line and not line.startswith("#")]
    match = re.fullmatch(r"abi\s+(\d+)\.(\d+)", lines[0])
    if not match:
        raise SystemExit(f"{path}: first entry must be 'abi MAJOR.MINOR'")
    return (int(match.group(1)), int(match.group(2))), set(lines[1:])


def defined_symbols(library: str, nm: str) -> set[str]:
    out = subprocess.run(
        [nm, "-g", "--defined-only", library],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    names = set()
    for line in out.splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[-2] in {"T", "W"}:
            names.add(fields[-1])
    return names


def main(argv: list[str]) -> int:
    if len(argv) not in (4, 5):
        print(__doc__, file=sys.stderr)
        return 2
    header_text = Path(argv[1]).read_text()
    version, listed = recorded(Path(argv[2]))
    nm = argv[4] if len(argv) == 5 else "nm"
    declared = header_functions(header_text)
    errors = []

    if version != header_version(header_text):
        errors.append(
            f"symbol list records ABI {version[0]}.{version[1]}, header "
            f"declares {header_version(header_text)[0]}."
            f"{header_version(header_text)[1]}"
        )
    for name in sorted(declared - listed):
        errors.append(
            f"{name}: declared but not recorded (record it and bump GPR_C_ABI_MINOR)"
        )
    for name in sorted(listed - declared):
        errors.append(
            f"{name}: recorded but no longer declared (an ABI "
            "break: bump GPR_C_ABI_MAJOR)"
        )
    defined = defined_symbols(argv[3], nm)
    for name in sorted(listed - defined):
        errors.append(f"{name}: recorded but not defined in {argv[3]}")

    for error in errors:
        print(error, file=sys.stderr)
    if not errors:
        print(
            f"C ABI {version[0]}.{version[1]}: {len(listed)} functions "
            "declared, recorded and defined"
        )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
