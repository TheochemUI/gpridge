# Copyright (c) gpridge developers
"""Cross-check the linked Cargo artifacts, their lockfiles and the build SBOM."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def assert_cargo_library(
    build: Path,
    components: dict,
    entries: dict,
    name: str,
    crate: str,
    directory: Path,
    *,
    subproject: str | None = None,
) -> None:
    import tomllib

    subproject = subproject or crate
    with (ROOT / "subprojects" / subproject / "Cargo.lock").open("rb") as lock:
        packages = tomllib.load(lock)["package"]
    (version,) = [
        pkg["version"]
        for pkg in packages
        if pkg["name"] == crate and "source" not in pkg
    ]
    entry = entries[name]
    assert entry["subproject"] == subproject
    assert entry["crate"] == crate
    artifact = Path(entry["path"]).resolve()
    assert artifact.is_relative_to(build.resolve())
    assert artifact.parent == directory.resolve()
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    component = components[name]
    assert component["version"] == version
    assert component["hashes"] == [{"alg": "SHA-256", "content": digest}]
    properties = {p["name"]: p["value"] for p in component["properties"]}
    assert properties["gpridge:version-source"] == "cargo-lock"
    assert properties["gpridge:meson-subproject"] == subproject
    assert properties["gpridge:artifact-origin"] == "in-tree"
    assert Path(properties["gpridge:artifact-path"]).name == artifact.name


def check_shared_libraries(document: Path, libraries: list[str]) -> None:
    """Use the link targets as the inventory, independently of the SBOM generator."""
    build = document.parent
    manifest = json.loads((build / "sbom-in-tree-libraries.json").read_text())
    entries = {entry["name"]: entry for entry in manifest}
    components = {c["name"]: c for c in json.loads(document.read_text())["components"]}
    crates = {"rgdesc": "rgdesc-capi", "rgconf": "rgconf-c-abi"}
    for name, crate in crates.items():
        if name not in libraries:
            assert name not in entries, f"unlinked {name} in build manifest"
            continue
        assert_cargo_library(
            build, components, entries, name, crate, build, subproject=name
        )


if __name__ == "__main__":
    check_shared_libraries(Path(sys.argv[1]), sys.argv[2:])
