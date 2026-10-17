#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check a Cap'n Proto schema against its recorded ordinals.

The record (<schema>.ordinals) lists every field and enumerant as
``Scope.name @N Type``. The check fails when a recorded member is missing,
has another ordinal or another type (a renumbering, retyping or removal
breaks every message already written), or when the schema has a member the
record lacks (record it in the same change that adds it).

Usage: check_capnp_evolution.py SCHEMA RECORD
       check_capnp_evolution.py --write SCHEMA RECORD
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

OPEN = re.compile(r"^(?:struct|enum|interface)\s+(\w+)\b[^{]*\{")
UNION = re.compile(r"^(\w+)\s*:\s*(?:union|group)\s*\{")
MEMBER = re.compile(r"^(\w+)\s*@(\d+)\s*(?::\s*([^=;]+?))?\s*(?:=[^;]*)?;")


def members(text: str) -> dict[str, str]:
    """Map 'Scope.name' to '@N Type' for every field and enumerant."""
    out: dict[str, str] = {}
    scope: list[str] = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        while line:
            if line.startswith("}"):
                if scope:
                    scope.pop()
                line = line[1:].strip()
                continue
            opened = OPEN.match(line) or UNION.match(line)
            if opened:
                scope.append(opened.group(1))
                line = line[opened.end() :].strip()
                continue
            member = MEMBER.match(line)
            if member and scope:
                name, ordinal, kind = member.groups()
                key = ".".join(scope + [name])
                kind = " ".join((kind or "").split())
                out[key] = f"@{ordinal} {kind}".rstrip()
                line = line[member.end() :].strip()
                continue
            break
    return out


def read_record(path: Path) -> dict[str, str]:
    record = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, rest = line.split(" ", 1)
        record[key] = rest
    return record


def main(argv: list[str]) -> int:
    write = "--write" in argv
    args = [a for a in argv[1:] if a != "--write"]
    if len(args) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    schema, record_path = Path(args[0]), Path(args[1])
    current = members(schema.read_text())
    if write:
        lines = [
            f"# Ordinals of {schema.name}, checked by "
            "scripts/check_capnp_evolution.py.",
            "# Append new members; never edit or delete a line.",
        ]
        lines += [f"{key} {value}" for key, value in sorted(current.items())]
        record_path.write_text("\n".join(lines) + "\n")
        return 0

    recorded = read_record(record_path)
    errors = []
    for key, value in sorted(recorded.items()):
        if key not in current:
            errors.append(f"{key}: recorded as {value} but removed")
        elif current[key] != value:
            errors.append(f"{key}: recorded as {value}, now {current[key]}")
    for key in sorted(set(current) - set(recorded)):
        errors.append(f"{key} {current[key]}: not recorded in {record_path}")
    for error in errors:
        print(error, file=sys.stderr)
    if not errors:
        print(f"{schema.name}: {len(current)} members match {record_path.name}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
