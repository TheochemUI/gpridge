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
    body = match.group("body")
    aliases = [""] if "name.empty()" in body else []
    return list(dict.fromkeys(aliases + re.findall(r'name == "([^"]+)"', body)))


# Values accepted by hand-written parsing logic in TomlConfigLoader.cpp,
# where parse_loader cannot infer enum alternatives.
VALUE_OVERRIDES: dict[str, list[str]] = {
    "band.convergence_force_norm": _force_norm_aliases(),
    "band.irc_saddle_hessian": ["measured", "model"],
    "linalg.mode": ["reproducible", "library"],
}

LOADER_CONSTRAINTS = {
    "linalg.threads": "value < 1",
    "uncertainty.rff_features": "value < 0",
    "uncertainty.rff_force_tol_fraction": (
        "!std::isfinite(value) || value < 0.0 || value >= 1.0"
    ),
}

# Largest finite binary64. jsonschema 4.26 rejects +inf against a finite
# maximum (inf > maximum) and -inf against a finite minimum, but every
# comparison with nan is false, so nan slips past both. The negated schema
# matches only nan: minimum 0 and exclusiveMaximum 0 both pass for it and
# for no other number.
_LARGEST_FINITE = 1.7976931348623157e308
_NAN_ONLY = {"type": "number", "minimum": 0, "exclusiveMaximum": 0}


def _reject_nonfinite(schema: dict[str, Any]) -> dict[str, Any]:
    bounded = dict(schema)
    if "maximum" not in bounded and "exclusiveMaximum" not in bounded:
        bounded["maximum"] = _LARGEST_FINITE
    if "minimum" not in bounded and "exclusiveMinimum" not in bounded:
        bounded["minimum"] = -_LARGEST_FINITE
    bounded["not"] = dict(_NAN_ONLY)
    return bounded


def _integral_schema(cpp_type: str, minimum: int | None = None) -> dict[str, Any]:
    node: dict[str, Any] = {
        "type": ["integer", "number"],
        "multipleOf": 1,
    }
    limits = {
        "int32_t": (-(2**31), 2**31 - 1),
        "int64_t": (-(2**63), 2**63 - 1),
        "uint32_t": (0, 2**32 - 1),
        "uint64_t": (0, 2**64 - 1),
    }
    try:
        type_minimum, type_maximum = limits[cpp_type]
    except KeyError as error:
        raise ValueError(f"No integer schema limits for {cpp_type}") from error
    node["minimum"] = type_minimum
    node["maximum"] = type_maximum
    if minimum is not None:
        node["minimum"] = minimum
    return node


def _schema_for_leaf(key: config.Key, loader_text: str) -> dict[str, Any]:
    if key.path == "uncertainty.rff_features":
        return {
            "oneOf": [
                _integral_schema(key.cpp_type, minimum=0),
                {"type": "string", "enum": ["auto"]},
            ]
        }
    if key.path == "uncertainty.rff_force_tol_fraction":
        # Loader: finite and in [0, 1). exclusiveMaximum rejects +inf;
        # the negated nan schema rejects nan.
        return _reject_nonfinite(
            {"type": "number", "minimum": 0, "exclusiveMaximum": 1}
        )
    if key.path == "band.lbfgs.newton_agreement":
        # GPNEBConfig::requireLbfgsNewtonAgreement: finite and >= 0.
        header = (ROOT / "gpr" / "neb" / "GPNEB.h").read_text(encoding="utf-8")
        if (
            "requireLbfgsNewtonAgreement" not in loader_text
            or "std::isfinite(value) && value >= 0.0" not in header
        ):
            raise RuntimeError(
                "Schema bound for band.lbfgs.newton_agreement no longer "
                "matches GPNEBConfig::requireLbfgsNewtonAgreement"
            )
        return _reject_nonfinite({"type": "number", "minimum": 0})
    if key.path == "oracle.metatomic.so3_policy":
        return {
            "type": "string",
            "pattern": "^(?:[rR][aA][wW]|[aA][lL][wW][aA][yY][sS]|"
            "[aA][dD][aA][pP][tT][iI][vV][eE])$",
        }
    values = list(config.enum_values(loader_text, key.path))
    values += VALUE_OVERRIDES.get(key.path, [])
    if values:
        # Preserve declaration order while deduplicating.
        values = list(dict.fromkeys(values))
        return {"type": "string", "enum": values}
    mapped = TYPE_MAP.get(key.cpp_type, "string")
    if mapped == "integer":
        minimum = 1 if key.path == "linalg.threads" else None
        return _integral_schema(key.cpp_type, minimum=minimum)
    return {"type": mapped}


def _check_loader_constraints(loader_text: str) -> None:
    for key, expression in LOADER_CONSTRAINTS.items():
        if expression not in loader_text:
            raise RuntimeError(
                f"Schema constraint for {key} no longer matches the TOML loader: "
                f"expected {expression!r}"
            )


def _node() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {},
    }


def generate() -> dict[str, Any]:
    loader_text = config.LOADER.read_text(encoding="utf-8")
    _check_loader_constraints(loader_text)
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
        if (
            not args.output.exists()
            or args.output.read_text(encoding="utf-8") != rendered
        ):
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
