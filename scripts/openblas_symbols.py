#!/usr/bin/env python3
"""Keep the static BLAS private to the libraries built against it."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

PREFIX = "gpridge_blas_"
# nm marks local text with t, global text with T. GNU unique symbols
# and indirect functions have lower-case types even in the global table.
DEFINITIONS = frozenset("ABCDGIRSTVWiu")


def archive_symbols(archive: Path) -> set[str]:
    """Read the installed archive, including its processor-specific kernels."""
    proc = subprocess.run(
        ["nm", "-g", "--defined-only", str(archive)], capture_output=True, text=True
    )
    if proc.returncode:
        raise SystemExit(f"{archive}: nm -g --defined-only failed: {proc.stderr}")
    names: set[str] = set()
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) != 3 or parts[1] not in DEFINITIONS:
            continue
        name = parts[2]
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", name):
            raise SystemExit(f"{archive}: invalid linker symbol {name!r}")
        names.add(name)
    if not names:
        raise SystemExit(f"{archive}: no defined global symbols")
    return names


def dynamic_symbols(dyn: str) -> tuple[set[str], set[str]]:
    """Separate imports from definitions in the output of nm -D."""
    imports: set[str] = set()
    exports: set[str] = set()
    for line in dyn.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] in {"U", "w", "v"}:
            imports.add(fields[1].split("@", 1)[0])
        elif len(fields) == 3 and fields[1] in DEFINITIONS:
            exports.add(fields[2].split("@", 1)[0])
    return imports, exports


def write_map(archive: Path, template: Path, target: Path) -> None:
    """Retain the batch API patterns and hide every implementation symbol."""
    names = sorted(archive_symbols(archive))
    source = template.read_text(encoding="utf-8")
    head, marker, tail = source.partition("  local:\n")
    if not marker:
        raise SystemExit(f"{template}: missing local section")
    entries = "".join(f"    {name};\n" for name in names)
    target.write_text(head + marker + entries + tail, encoding="utf-8")


def write_response(names: set[str], target: Path) -> None:
    """Force archive extraction before assigning the private alias."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(
            f"-u {name}\n--defsym={PREFIX}{name}={name}\n" for name in sorted(names)
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    if args.archive:
        (template,) = args.inputs
        write_map(args.archive, template, args.output)
    else:
        # IRA and ScaLAPACK can import the same routine. Define each alias
        # once, independent of the order in which the libraries build.
        rows = dict.fromkeys(
            line
            for src in args.inputs
            for line in src.read_text(encoding="utf-8").splitlines(keepends=True)
        )
        args.output.write_text("".join(rows), encoding="utf-8")


if __name__ == "__main__":
    main()
