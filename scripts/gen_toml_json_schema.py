#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Generate the machine-readable JSON Schema for gprn TOML configs.

Single source of truth:
  - managers/io/TomlConfigLoader.cpp (setIfPresent + enum parsers + allow-lists)
  - schema/params.capnp (field defaults and comments)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

import gen_config_reference as config

ROOT = config.ROOT
OUTPUT = ROOT / "schema" / "toml-config.schema.json"
FORCE_NORM_HEADER = ROOT / "gpr" / "auxiliary" / "ForceNorm.h"

TYPE_MAP = {
    "bool": "boolean",
    "double": "number",
    "int32_t": "integer",
    "int64_t": "integer",
    "uint32_t": "integer",
    "uint64_t": "integer",
    "std::string": "string",
}


def _force_norm_aliases() -> list[str]:
    text = FORCE_NORM_HEADER.read_text(encoding="utf-8")
    match = re.search(
        r"parseForceNorm\([^{]*\{(?P<body>.*?)\n\}",
        text,
        re.S,
    )
    if not match:
        raise RuntimeError(f"parseForceNorm not found in {FORCE_NORM_HEADER}")
    return list(dict.fromkeys(re.findall(r'name == "([^"]+)"', match.group("body"))))


# Values accepted by hand-written parsing logic in TomlConfigLoader.cpp,
# where parse_loader cannot infer enum alternatives.
VALUE_OVERRIDES: dict[str, list[str]] = {
    "band.convergence_force_norm": _force_norm_aliases(),
    "band.irc_saddle_hessian": ["measured", "model"],
    "linalg.mode": ["reproducible", "library"],
}


def _integral_schema(minimum: int | None = None) -> dict[str, Any]:
    node: dict[str, Any] = {
        "type": ["integer", "number"],
        "multipleOf": 1,
    }
    if minimum is not None:
        node["minimum"] = minimum
    return node


def _schema_for_leaf(key: config.Key, loader_text: str) -> dict[str, Any]:
    if key.path == "uncertainty.rff_features":
        return {
            "oneOf": [
                _integral_schema(minimum=1),
                {"type": "string", "enum": ["auto"]},
            ]
        }
    values = list(config.enum_values(loader_text, key.path))
    values += VALUE_OVERRIDES.get(key.path, [])
    if values:
        # Preserve declaration order while deduplicating.
        values = list(dict.fromkeys(values))
        return {"type": "string", "enum": values}
    mapped = TYPE_MAP.get(key.cpp_type, "string")
    if mapped == "integer":
        minimum = 0 if key.cpp_type.startswith("uint") else None
        return _integral_schema(minimum=minimum)
    return {"type": mapped}


def _node() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {},
    }


def generate() -> dict[str, Any]:
    loader_text = config.LOADER.read_text(encoding="utf-8")
    structs = config.parse_schema(config.SCHEMA.read_text(encoding="utf-8"))
    keys = config.parse_loader(loader_text, structs)

    schema: dict[str, Any] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://theochemui.github.io/gpridge/schema/toml-config.schema.json",
        "title": "gprn TOML configuration",
        "type": "object",
        "additionalProperties": False,
        "properties": {},
    }
    properties: dict[str, Any] = schema["properties"]

    for key in keys:
        path = [*key.table.split("."), key.name]
        level = properties
        for index, part in enumerate(path):
            is_leaf = index == len(path) - 1
            if is_leaf:
                level[part] = _schema_for_leaf(key, loader_text)
            else:
                if part not in level:
                    level[part] = _node()
                level = level[part]["properties"]

    # [oracle.parameters] is dynamic: keys come from rgpot PotentialConfig.
    oracle = properties.setdefault("oracle", _node())
    oracle_props = oracle["properties"]
    oracle_props["parameters"] = {
        "type": "object",
        "description": (
            "Dynamic rgpot PotentialConfig arm in snake_case; unknown fields "
            "are rejected by the Cap'n Proto schema at load time."
        ),
        "additionalProperties": True,
    }

    return schema


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="write the schema")
    mode.add_argument(
        "--check", action="store_true", help="fail when the checked-in file is stale"
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    rendered = json.dumps(generate(), indent=2, sort_keys=True) + "\n"
    if args.check:
        if not args.output.exists() or args.output.read_text(encoding="utf-8") != rendered:
            print(
                f"{args.output.relative_to(ROOT)} is stale; run "
                "python scripts/gen_toml_json_schema.py --write"
            )
            return 1
        print(f"{args.output.relative_to(ROOT)} up to date")
        return 0

    args.output.write_text(rendered, encoding="utf-8")
    print(f"wrote {args.output.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
