# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers

"""Build identity: library version, SBOM digest, and dependency versions.

The build inventory is the installed CycloneDX SBOM whose SHA-256 the
library embeds. The native runtime component registry
(``gpr_optim.provenance.component_registry``) describes what the running
process loaded; it is reported next to the build inventory, never in place
of it.

``read_build_info`` is the function. The module stays importable as
``gpr_optim.build_info``; the package does not rebind that name.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

_SBOM_NAMES = (
    "gpridge.cdx.json",
    "gpridge.spdx.json",
    "gpridge.spdx3.json",
)


class SbomLookupError(RuntimeError):
    """An installed SBOM is missing or does not match the library digest."""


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


def sbom_directories(module_file: Path | None = None) -> list[Path]:
    """Places an installed or just-generated SBOM may live.

    Search order is ``GPRIDGE_SBOM_DIR`` when it is set, the ``sbom``
    directory next to this module, then ``<prefix>/share/gpridge/sbom``
    for each ancestor of the module and for the interpreter prefix. A
    non-Python install keeps the documents under that share directory.
    """
    origin = Path(module_file or __file__).resolve()
    found: list[Path] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        key = os.path.normpath(str(path))
        if key not in seen:
            seen.add(key)
            found.append(path)

    override = os.environ.get("GPRIDGE_SBOM_DIR", "").strip()
    if override:
        add(Path(override))
    add(origin.parent / "sbom")
    for ancestor in origin.parents:
        add(ancestor / "share" / "gpridge" / "sbom")
        if ancestor == Path(ancestor.anchor):
            break
    add(Path(sys.prefix) / "share" / "gpridge" / "sbom")
    base_prefix = getattr(sys, "base_prefix", "")
    if base_prefix:
        add(Path(base_prefix) / "share" / "gpridge" / "sbom")
    return found


def _complete_documents(directory: Path) -> dict[str, bytes] | None:
    paths = [directory / name for name in _SBOM_NAMES]
    if not all(path.is_file() for path in paths):
        return None
    return {path.name: path.read_bytes() for path in paths}


def _same_directory(left: Path, right: Path) -> bool:
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return os.path.normpath(str(left)) == os.path.normpath(str(right))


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


def _select_documents(
    embedded_digest: str,
) -> tuple[dict[str, bytes] | None, str]:
    """Pick an SBOM directory and the digest to report.

    A ``GPRIDGE_SBOM_DIR`` whose CycloneDX digest does not match the
    embedded digest is stale: try the later directories. If none match,
    raise ``SbomLookupError`` naming that variable. Any other directory
    that does not match is an install error, also ``SbomLookupError``.
    """
    override_text = os.environ.get("GPRIDGE_SBOM_DIR", "").strip()
    override = Path(override_text) if override_text else None
    stale: tuple[Path, str] | None = None
    for directory in sbom_directories():
        documents = _complete_documents(directory)
        if documents is None:
            continue
        file_digest = hashlib.sha256(documents["gpridge.cdx.json"]).hexdigest()
        if embedded_digest and file_digest != embedded_digest:
            if override is not None and _same_directory(directory, override):
                stale = (directory, file_digest)
                continue
            raise SbomLookupError(
                f"{directory} CycloneDX digest {file_digest} does not match "
                f"the embedded SBOM digest {embedded_digest}"
            )
        return documents, embedded_digest or file_digest
    if stale is not None:
        directory, file_digest = stale
        raise SbomLookupError(
            f"GPRIDGE_SBOM_DIR={directory} is stale: CycloneDX digest "
            f"{file_digest} does not match the embedded SBOM digest "
            f"{embedded_digest}, and no later SBOM directory matched"
        )
    if embedded_digest:
        raise SbomLookupError(
            "the library embeds SBOM digest "
            f"{embedded_digest}, but no complete installed SBOM was found"
        )
    return None, embedded_digest


def _runtime_components() -> list[dict[str, Any]] | None:
    """The native runtime component registry, or None without the extension."""
    try:
        from gpr_optim.provenance import component_registry
    except ImportError:
        return None
    record = component_registry()
    components = record.get("components") if isinstance(record, dict) else None
    if not isinstance(components, list):
        return []
    return [dict(item) for item in components if isinstance(item, dict)]


def read_build_info() -> dict[str, Any]:
    """Version, SBOM digest, the build inventory, and the runtime components.

    ``dependencies`` are the CycloneDX components keyed by package URL and
    ``source`` is ``build-sbom``. ``digest_verified`` is true when
    ``gpr_optim._core.build_info`` supplied the digest compiled from
    ``gpr_sbom_digest.h`` and the installed CycloneDX bytes match it.

    A library built with ``-Dsbom=disabled`` embeds an empty digest. Then
    ``source`` is ``sbom-disabled``, ``dependencies`` is empty, and no
    directory is searched: another installation's SBOM does not describe
    this build. Without the extension, the first complete installed SBOM is
    read unverified; if there is none, ``SbomLookupError`` is raised.

    ``runtime_components`` is ``gpr_optim.provenance.component_registry()``'s
    component list, or None when the extension is not importable.
    """
    embedded = _core_build_info()
    runtime = _runtime_components()
    if embedded is not None and not embedded.get("sbom_sha256"):
        return {
            "version": embedded.get("version", ""),
            "sbom_sha256": "",
            "source_date_epoch": embedded.get("source_date_epoch", ""),
            "dependencies": {},
            "source": "sbom-disabled",
            "digest_verified": False,
            "runtime_components": runtime,
        }
    embedded_digest = embedded["sbom_sha256"] if embedded is not None else ""
    documents, digest = _select_documents(embedded_digest)
    if documents is None:
        raise SbomLookupError(
            "gpr_optim._core is not importable and no complete installed SBOM was found"
        )
    version = embedded.get("version", "") if embedded is not None else ""
    cyclonedx = json.loads(documents["gpridge.cdx.json"])
    dependencies: dict[str, Any] = {}
    if isinstance(cyclonedx, dict):
        component = cyclonedx.get("metadata", {}).get("component", {})
        if not version and isinstance(component, dict):
            version = str(component.get("version") or "")
        dependencies = _dependencies_from_cyclonedx(cyclonedx)
    return {
        "version": version,
        "sbom_sha256": digest,
        "source_date_epoch": (
            embedded.get("source_date_epoch", "") if embedded is not None else ""
        ),
        "dependencies": dependencies,
        "source": "build-sbom",
        "digest_verified": bool(embedded_digest) and digest == embedded_digest,
        "runtime_components": runtime,
    }
