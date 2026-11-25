#!/usr/bin/env python3
"""Verify the declarative gprn option catalogue against canonical sources.

``schema/params.capnp`` owns defaults and types.  The catalogue makes the
public spelling and its projections explicit; it intentionally does not
implement a second configuration parser.
"""

from __future__ import annotations

import argparse
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import gen_config_reference as config  # noqa: E402

CATALOGUE = ROOT / "schema" / "option_surfaces.toml"
REQUIRED_SURFACES = {"toml", "capnp", "cli"}


def expected_options():
    loader = config.LOADER.read_text()
    structs = config.parse_schema(config.SCHEMA.read_text())
    keys = config.parse_loader(loader, structs)
    overrides = config.cli.load_overrides()
    problems = config.Problems()
    config.check_allow_lists(keys, config.parse_allow_lists(loader), problems)
    rows = config.build_rows(keys, structs, loader, overrides, problems)
    if problems:
        return {}, [f"canonical reference is invalid: {problem}" for problem in problems]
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
            f"{owner[0]}.{owner[1]}"
            if all(owner)
            else "dynamic:rgpot.PotentialConfig"
        )
    return {key: (*value, owners[key]) for key, value in rendered.items()}, []


def check(path: Path = CATALOGUE) -> list[str]:
    expected, problems = expected_options()
    try:
        declared = tomllib.loads(path.read_text()).get("option", [])
    except (OSError, tomllib.TOMLDecodeError) as error:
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
                f"{key}: surfaces must declare at least "
                f"{sorted(REQUIRED_SURFACES)}"
            )

    # Keep the loader's enum parser and the checked-in catalogue synchronized.
    loader_text = config.LOADER.read_text()
    for key in sorted(set(expected) & set(by_key)):
        catalogue_values = config.enum_tokens_from_catalogue(
            str(by_key[key].get("type", ""))
        )
        loader_values = config.loader_enum_values(loader_text, key)
        if loader_values and list(dict.fromkeys(loader_values)) != catalogue_values:
            problems.append(
                f"{key}: enum values drifted; loader has {loader_values!r}, "
                f"catalogue has {catalogue_values!r}"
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
