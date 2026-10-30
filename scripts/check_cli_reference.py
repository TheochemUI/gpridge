#!/usr/bin/env python3
"""Check that the CLI reference pages match the --help tables.

gprn prints its --help from the kFlagDocs table in main_neb.cpp: one
{"Group", "--flag <arg>", "text"} row per flag. docs/cli_reference.md must
list the same flags, each under a section named after its group.

gprd prints its --help from the Argum::Option registrations in main.cpp and
gpr/cli/PotentialOptions.h. docs/cli_reference_gprd.md must list the same
flags with the same argument name.

The script reads the sources only; it needs no build. It exits 1 and prints
every mismatch when the pages and the sources disagree.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLAG = r"--[A-Za-z][\w-]*"

# Argument names that the PotentialOptions.h helpers pass to Option.argName.
HELPER_ARGS = {"text": "VALUE", "integer": "N"}


def md_rows(path: Path):
    """(section, cells) for every table row that starts with a flag."""
    section = None
    for line in path.read_text().splitlines():
        heading = re.match(r"#{2,3} (.+)", line)
        if heading:
            section = heading.group(1).strip()
            continue
        if line.startswith("| `--"):
            cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
            yield section, cells


def check_gprn() -> list[str]:
    src = (ROOT / "main_neb.cpp").read_text()
    help_rows = re.findall(
        r'\{"([^"]+)",\s*"(' + FLAG + r')[^"]*"', src
    )
    groups = {flag: group for group, flag in help_rows}
    page = ROOT / "docs" / "cli_reference.md"
    sections: dict[str, str] = {}
    for section, cells in md_rows(page):
        for flag in re.findall("`(" + FLAG + ")", cells[0]):
            sections.setdefault(flag, section)
    sections.pop("--help", None)
    errors = []
    for flag in sorted(set(groups) - set(sections)):
        errors.append(f"gprn: {flag} is in --help but not in {page.name}")
    for flag in sorted(set(sections) - set(groups)):
        errors.append(f"gprn: {flag} is in {page.name} but not in --help")
    for flag in sorted(set(groups) & set(sections)):
        if groups[flag] != sections[flag]:
            errors.append(
                f"gprn: {flag} is in --help group '{groups[flag]}' but under "
                f"'{sections[flag]}' in {page.name}"
            )
    return errors


def gprd_options() -> dict[str, str]:
    """flag -> argument name as gprd --help prints it."""
    src = (ROOT / "main.cpp").read_text() + (
        ROOT / "gpr" / "cli" / "PotentialOptions.h"
    ).read_text()
    out: dict[str, str] = {}
    for m in re.finditer(r'(\w+)\(\s*"(' + FLAG + r')"', src):
        kind, flag = m.groups()
        if kind == "rejectFlagValue":
            continue
        if kind in HELPER_ARGS:
            out.setdefault(flag, HELPER_ARGS[kind])
            continue
        chain = src[m.end():].split(";", 1)[0]
        arg = re.search(r'\.argName\("([^"]*)"\)', chain)
        out.setdefault(flag, arg.group(1) if arg else "")
    return out


def check_gprd() -> list[str]:
    options = gprd_options()
    page = ROOT / "docs" / "cli_reference_gprd.md"
    documented: dict[str, str] = {}
    for _, cells in md_rows(page):
        flag = re.match("`(" + FLAG + ")`", cells[0]).group(1)
        arg = cells[1].strip("`").replace("\\|", "|")
        documented[flag] = "" if arg in ("", "none") else arg
    errors = []
    for flag in sorted(set(options) - set(documented)):
        errors.append(f"gprd: {flag} is in --help but not in {page.name}")
    for flag in sorted(set(documented) - set(options)):
        errors.append(f"gprd: {flag} is in {page.name} but not in --help")
    for flag in sorted(set(options) & set(documented)):
        if options[flag] != documented[flag]:
            errors.append(
                f"gprd: {flag} takes '{options[flag]}' in --help but "
                f"'{documented[flag]}' in {page.name}"
            )
    return errors


def main() -> int:
    errors = check_gprn() + check_gprd()
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("gprn and gprd reference pages match their --help tables")
    return 0


if __name__ == "__main__":
    sys.exit(main())
