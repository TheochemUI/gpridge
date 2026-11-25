# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers

"""Read the build component registry exposed by the provenance layer."""

from __future__ import annotations

import importlib
import json
from typing import Any

_MODULES = ("gpr_optim.provenance", "gpr_optim._core")


def find_accessor() -> Any | None:
    """Return the first callable component registry accessor, if present."""
    for name in _MODULES:
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        function = getattr(module, "component_registry", None)
        if callable(function):
            return function
    return None


def dependencies_from_record(value: Any) -> dict[str, Any]:
    """Return a dependency map keyed by package URL."""
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        return {"registry": value}
    embedded = value.get("canonical_json")
    if isinstance(embedded, (str, bytes)):
        return dependencies_from_record(embedded)
    components = value.get("components")
    if not isinstance(components, list):
        return value
    dependencies: dict[str, Any] = {}
    for component in components:
        if not isinstance(component, dict):
            continue
        name = str(component.get("name", ""))
        version = str(component.get("version", ""))
        purl = component.get("purl")
        if not isinstance(purl, str) or not purl:
            purl = f"pkg:generic/{name}@{version}" if version else f"pkg:generic/{name}"
        dependencies[purl] = {
            "name": name,
            "version": version,
            "license": component.get("license"),
            "build_options": component.get("build_options", component.get("options")),
            "inputs": component.get("inputs"),
            "sha256": component.get("sha256", ""),
        }
    return dependencies
