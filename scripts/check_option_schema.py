#!/usr/bin/env python3
"""Verify the declarative gprn option catalogue against canonical sources.

``schema/params.capnp`` owns defaults and types.  The catalogue makes the
public spelling and its projections explicit; it intentionally does not
implement a second configuration parser.

The schema is the source file. This script does not run ``capnp`` or look
up a Python site-packages layout, so ``-Duse_capnp=false`` and an EESSI
module that has no Cap'n Proto package still check the tree.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    sys.stderr.write("check_option_schema.py needs Python 3.11 or newer (tomllib)\n")
    raise SystemExit(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gen_config_reference as config  # noqa: E402

CATALOGUE = ROOT / "schema" / "option_surfaces.toml"
REQUIRED_SURFACES = {"toml", "capnp", "cli"}


def _text(path: Path) -> str:
    # LC_ALL=C (EasyBuild/EESSI) makes Path.read_text() use ASCII.
    return path.read_text(encoding="utf-8")


def expected_options():
    try:
        loader = _text(config.LOADER)
        schema_text = _text(config.SCHEMA)
    except OSError as error:
        return {}, [f"cannot read canonical schema sources: {error}"]
    structs = config.parse_schema(schema_text)
    keys = config.parse_loader(loader, structs)
    overrides = config.cli.load_overrides()
    problems = config.Problems()
    config.check_allow_lists(keys, config.parse_allow_lists(loader), problems)
    rows = config.build_rows(keys, structs, loader, overrides, problems)
    if problems:
        return {}, [
            f"canonical reference is invalid: {problem}" for problem in problems
        ]
    rendered = {
        f"{table}.{name}": (option_type, flags, default, description)
        for table, entries in rows.items()
        for name, option_type, flags, default, description in entries
    }
    owners = {}
    for key in keys:
        owner = config.SCHEMA_FIELD_OVERRIDES.get(key.path) or (
            key.struct,
            key.field,
        )
        owners[key.path] = (
            f"{owner[0]}.{owner[1]}" if all(owner) else "dynamic:rgpot.PotentialConfig"
        )
    return {key: (*value, owners[key]) for key, value in rendered.items()}, []


def check(path: Path = CATALOGUE) -> list[str]:
    expected, problems = expected_options()
    try:
        declared = tomllib.loads(_text(path)).get("option", [])
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as error:
        return problems + [f"cannot read {path}: {error}"]

    by_key: dict[str, dict] = {}
    for entry in declared:
        key = entry.get("key")
        if not isinstance(key, str) or not key:
            problems.append("an [[option]] entry has no string key")
            continue
        if key in by_key:
            problems.append(f"{key}: duplicate catalogue entry")
        by_key[key] = entry

    for key in sorted(set(expected) - set(by_key)):
        problems.append(f"{key}: missing from option catalogue")
    for key in sorted(set(by_key) - set(expected)):
        problems.append(f"{key}: no longer read by TomlConfigLoader")

    for key in sorted(set(expected) & set(by_key)):
        option_type, cli, default, doc, capnp = expected[key]
        entry = by_key[key]
        for field, actual in {
            "type": option_type,
            "default": default,
            "doc": doc,
            "capnp": capnp,
            "cli": cli,
        }.items():
            if entry.get(field) != actual:
                problems.append(
                    f"{key}: {field} is {entry.get(field)!r}, expected {actual!r}"
                )
        surfaces = entry.get("surfaces")
        if not isinstance(surfaces, list) or not REQUIRED_SURFACES <= set(surfaces):
            problems.append(
                f"{key}: surfaces must declare at least {sorted(REQUIRED_SURFACES)}"
            )
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, default=CATALOGUE)
    args = parser.parse_args()
    problems = check(args.catalogue)
    if problems:
        print("option schema drift:", file=sys.stderr)
        print("\n".join(f"  {problem}" for problem in problems), file=sys.stderr)
        return 1
    print(f"option schema up to date ({len(expected_options()[0])} options)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
