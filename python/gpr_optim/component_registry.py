# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers

"""The only reader of the build component registry.

The config-provenance work owns that registry: components, versions, build
options, inputs, the canonical JSON, and its SHA-256. Callers that write
CycloneDX or SPDX documents use this module and do not scan the tree
themselves. ``component_registry`` is looked up on ``gpr_optim.provenance``
and ``gpr_optim._core``. When it is callable, its return value is the
record and ``eb-stack inventory sbom --registry`` serializes it. Until that
accessor exists, ``write_documents`` is the stand-in and asks eb-stack to
read the Meson, pixi, and wheel inputs. That stand-in is the one place to
replace.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

ACCESSOR_ATTRIBUTES = ("component_registry",)
_MODULES = ("gpr_optim.provenance", "gpr_optim._core")


def find_accessor() -> Any | None:
    """The other agent's registry function, or None. No signature is invented."""
    modules = []
    for name in _MODULES:
        try:
            modules.append(importlib.import_module(name))
        except Exception:
            continue
    for module in modules:
        for attribute in ACCESSOR_ATTRIBUTES:
            function = getattr(module, attribute, None)
            if callable(function):
                return function
    return None


def canonical_document(value: Any) -> tuple[str, str | None]:
    """Canonical JSON text and the producer's SHA-256, if they passed one.

    A string or bytes value is the canonical document and is not reformatted.
    A mapping may carry that document as ``canonical_json`` plus ``sha256``
    or ``canonical_sha256``. A mapping without ``canonical_json`` is
    serialized with sorted keys so a dict return is still deterministic.
    """
    if isinstance(value, bytes):
        text = value.decode("utf-8")
        return text, _declared_sha(json.loads(text))
    if isinstance(value, str):
        return value, _declared_sha(json.loads(value))
    if isinstance(value, dict):
        embedded = value.get("canonical_json")
        if isinstance(embedded, str):
            return embedded, _declared_sha(value) or _declared_sha(json.loads(embedded))
        if isinstance(embedded, bytes):
            text = embedded.decode("utf-8")
            return text, _declared_sha(value) or _declared_sha(json.loads(text))
        text = json.dumps(value, sort_keys=True, separators=(",", ":"))
        return text, _declared_sha(value)
    raise TypeError("component_registry must return JSON text or a mapping")


def _declared_sha(value: Any) -> str | None:
    if not isinstance(value, dict):
        return None
    for key in ("sha256", "canonical_sha256"):
        item = value.get(key)
        if isinstance(item, str) and len(item) == 64:
            return item
    return None


def dependencies_from_record(value: Any) -> dict[str, Any]:
    """Dependency map keyed by package URL, from a registry record."""
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, bytes):
        value = json.loads(value.decode("utf-8"))
    if not isinstance(value, dict):
        return {"registry": value}
    embedded = value.get("canonical_json")
    if isinstance(embedded, str):
        return dependencies_from_record(embedded)
    components = value.get("components")
    if isinstance(components, list):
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
                "license": component.get("license", "NOASSERTION"),
                "build_options": component.get("build_options", component.get("options")),
                "inputs": component.get("inputs"),
                "sha256": component.get("sha256", ""),
            }
        return dependencies
    return value


def _existing_dir(path: Path) -> Path | None:
    return path if path.is_dir() else None


def vendor_dirs(root: Path) -> list[Path]:
    """Cargo vendor trees. A missing tree is skipped, not an error."""
    found: list[Path] = []
    cargo_home = root / "subprojects" / "cargo-home"
    if cargo_home.is_dir():
        found.append(cargo_home)
    subprojects = root / "subprojects"
    if not subprojects.is_dir():
        return found
    seen = {cargo_home.resolve()} if cargo_home.is_dir() else set()
    for checksum in subprojects.rglob(".cargo-checksum.json"):
        vendor = checksum.parent
        if vendor.name == "vendor":
            candidate = vendor
        else:
            candidate = vendor.parent if vendor.parent.name == "vendor" else vendor
        resolved = candidate.resolve()
        if resolved in seen or not candidate.is_dir():
            continue
        seen.add(resolved)
        found.append(candidate)
    return found


def resolve_eb_stack(eb_stack: str) -> str:
    if os.path.sep in eb_stack or Path(eb_stack).is_file():
        return eb_stack
    found = shutil.which(eb_stack)
    if found is None:
        raise SystemExit(f"eb-stack not found: {eb_stack}")
    return found


def write_documents(
    *,
    root: Path,
    name: str,
    version: str,
    license_text: str,
    epoch: str,
    eb_stack: str,
    out_dir: Path,
    meson_info: Path | None = None,
) -> str:
    """Write the three inventory documents. Returns ``config-provenance`` or
    ``eb-stack-inventory``, naming which record was serialized.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    binary = resolve_eb_stack(eb_stack)
    accessor = find_accessor()
    if accessor is not None:
        text, _sha = canonical_document(accessor())
        registry = out_dir / "component-registry.json"
        registry.write_text(text, encoding="utf-8")
        subprocess.run(
            [
                binary,
                "inventory",
                "sbom",
                "--name",
                name,
                "--version",
                version,
                "--license",
                license_text,
                "--source-date-epoch",
                epoch,
                "--registry",
                str(registry),
                "--out-dir",
                str(out_dir),
            ],
            check=True,
        )
        return "config-provenance"
    command = [
        binary,
        "inventory",
        "sbom",
        "--name",
        name,
        "--version",
        version,
        "--license",
        license_text,
        "--source-root",
        str(root),
        "--source-date-epoch",
        epoch,
        "--out-dir",
        str(out_dir),
    ]
    wraps = _existing_dir(root / "subprojects")
    if wraps is not None and any(wraps.glob("*.wrap")):
        command.extend(["--meson-wraps", str(wraps)])
    meson_build = root / "meson.build"
    if meson_build.is_file():
        command.extend(["--meson-build", str(meson_build)])
    info = meson_info if meson_info is not None else root / "meson-info"
    if (info / "intro-dependencies.json").is_file():
        command.extend(["--meson-info", str(info)])
    lock = root / "pixi.lock"
    if lock.is_file():
        command.extend(["--pixi-lock", str(lock)])
    project = root / "pyproject.toml"
    if project.is_file():
        command.extend(["--pyproject", str(project)])
    python_root = _existing_dir(root / "python" / "gpr_optim")
    if python_root is not None:
        command.extend(["--python-root", str(python_root)])
    for vendor in vendor_dirs(root):
        command.extend(["--vendor-dir", str(vendor)])
    subprocess.run(command, check=True)
    return "eb-stack-inventory"


def document_digest(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.read_bytes())
    return digest.hexdigest()
