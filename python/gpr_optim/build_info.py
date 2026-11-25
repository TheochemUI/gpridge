# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers

"""Build identity: library version, SBOM digest, and dependency versions.

The component registry belongs to the config-provenance work. This module
reads it through ``gpr_optim.component_registry``, which is the only lookup.
Until that accessor is importable, the dependency list is the installed
CycloneDX SBOM and ``source`` is ``gpridge-internal-fallback``.
"""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import suppress
from pathlib import Path
from typing import Any

_SBOM_NAMES = (
    "gpridge.cdx.json",
    "gpridge.spdx.json",
    "gpridge.spdx3.json",
)


def _runtime_dependency_versions() -> Any | None:
    """The other agent's function, looked up by name. No signature is invented."""
    modules = []
    with suppress(ImportError):
        from gpr_optim import provenance

        modules.append(provenance)
    with suppress(ImportError):
        from gpr_optim import _core as core

        modules.append(core)
    for module in modules:
        function = getattr(module, "runtime_dependency_versions", None)
        if callable(function):
            return function()
    return None


def _core_build_info() -> dict[str, str] | None:
    try:
        import gpr_optim._core as core
    except ImportError:
        return None
    function = getattr(core, "build_info", None)
    if not callable(function):
        return None
    value = function()
    if not isinstance(value, dict):
        return None
    return {str(key): "" if item is None else str(item) for key, item in value.items()}


def sbom_directories() -> list[Path]:
    """Places an installed or just-generated SBOM may live."""
    found = []
    override = os.environ.get("GPRIDGE_SBOM_DIR", "").strip()
    if override:
        found.append(Path(override))
    found.append(Path(__file__).resolve().parent / "sbom")
    return found


def _load_documents() -> dict[str, bytes] | None:
    for directory in sbom_directories():
        paths = [directory / name for name in _SBOM_NAMES]
        if all(path.is_file() for path in paths):
            return {path.name: path.read_bytes() for path in paths}
    return None


def _dependencies_from_cyclonedx(document: dict[str, Any]) -> dict[str, Any]:
    components = document.get("components")
    if not isinstance(components, list):
        return {}
    dependencies: dict[str, Any] = {}
    for component in components:
        if not isinstance(component, dict):
            continue
        purl = component.get("purl")
        if not isinstance(purl, str) or not purl:
            continue
        hashes = []
        for item in component.get("hashes") or []:
            if isinstance(item, dict) and "alg" in item and "content" in item:
                hashes.append({"alg": item["alg"], "content": item["content"]})
        license_text = ""
        licenses = component.get("licenses")
        if isinstance(licenses, list) and licenses:
            first = licenses[0]
            if isinstance(first, dict):
                if isinstance(first.get("expression"), str):
                    license_text = first["expression"]
                elif isinstance(first.get("license"), dict):
                    named = first["license"]
                    license_text = str(
                        named.get("id") or named.get("name") or license_text
                    )
        dependencies[purl] = {
            "name": component.get("name", ""),
            "version": component.get("version", ""),
            "license": license_text,
            "hashes": hashes,
        }
    return dependencies


def build_info() -> dict[str, Any]:
    """Version, SBOM digest, and the dependency list.

    ``source`` is ``config-provenance`` when ``component_registry`` answered,
    and ``runtime`` when only ``runtime_dependency_versions`` answered.
    Until either exists, ``source`` is ``gpridge-internal-fallback`` and the
    dependency list is the CycloneDX components. The extension's Python
    ``build_info`` result supplies the digest when it is available. The
    registry answer replaces that list; the SBOM is not parsed into a second
    inventory.
    """
    from gpr_optim.component_registry import dependencies_from_record, find_accessor

    embedded = _core_build_info() or {}
    documents = _load_documents()
    digest = embedded.get("sbom_sha256", "")
    recorded_epoch = embedded.get("source_date_epoch", "")
    version = embedded.get("version", "")
    dependencies: dict[str, Any] = {}
    if documents is not None:
        file_digest = hashlib.sha256(documents["gpridge.cdx.json"]).hexdigest()
        if not digest:
            digest = file_digest
        elif digest != file_digest:
            raise ValueError(
                "embedded SBOM digest does not match the installed CycloneDX SBOM"
            )
        cyclonedx = json.loads(documents["gpridge.cdx.json"])
        if isinstance(cyclonedx, dict):
            component = cyclonedx.get("metadata", {}).get("component", {})
            if not version and isinstance(component, dict):
                version = str(component.get("version") or "")
            dependencies = _dependencies_from_cyclonedx(cyclonedx)
    source = "gpridge-internal-fallback"
    accessor = find_accessor()
    if accessor is not None:
        dependencies = dependencies_from_record(accessor())
        source = "config-provenance"
    else:
        runtime = _runtime_dependency_versions()
        if runtime is not None:
            dependencies = (
                runtime if isinstance(runtime, dict) else {"runtime": runtime}
            )
            source = "runtime"
    return {
        "version": version,
        "sbom_sha256": digest,
        "source_date_epoch": recorded_epoch,
        "dependencies": dependencies,
        "source": source,
    }
