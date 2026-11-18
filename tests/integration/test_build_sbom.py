"""The build SBOM eb-stack writes for this tree is stable and well shaped.

CycloneDX 1.6 and SPDX schema validation lives in eb-stack's inventory
test, next to the schemas that test vendors. This tree does not copy
those documents.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "scripts" / "gen_build_sbom.py"


def _eb_stack() -> str | None:
    chosen = os.environ.get("EB_STACK", "eb-stack")
    if Path(chosen).is_file():
        return chosen
    return shutil.which(chosen)


def _meson_names(text: str) -> list[str]:
    """The same calls eb-stack records: dependency() and subproject() names."""
    names: list[str] = []
    offset = 0
    while offset < len(text):
        rest = text[offset:]
        indexes = [rest.find(word) for word in ("dependency", "subproject")]
        indexes = [index for index in indexes if index >= 0]
        if not indexes:
            break
        index = min(indexes)
        absolute = offset + index
        word = "dependency" if rest[index:].startswith("dependency") else "subproject"
        before = absolute == 0 or not (text[absolute - 1].isalnum() or text[absolute - 1] == "_")
        after_at = absolute + len(word)
        after = after_at >= len(text) or not (text[after_at].isalnum() or text[after_at] == "_")
        if before and after:
            paren = text.find("(", after_at)
            if paren >= 0:
                body = text[paren + 1 :].lstrip()
                if body[:1] in {"'", '"'}:
                    end = body.find(body[0], 1)
                    if end > 1:
                        name = body[1:end]
                        if name not in names:
                            names.append(name)
        offset = absolute + 1
    names.sort()
    return names


def _generate(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(GENERATOR),
        "--source-root",
        str(ROOT),
        "--name",
        "gpr_optim",
        "--version",
        "0.7.0",
        "--license",
        "MIT",
        "--cdx",
        str(out / "gpridge.cdx.json"),
        "--spdx",
        str(out / "gpridge.spdx.json"),
        "--spdx3",
        str(out / "gpridge.spdx3.json"),
        "--sha",
        str(out / "gpridge.sbom.sha256"),
        "--header",
        str(out / "gpr_sbom_digest.h"),
    ]
    if os.environ.get("EB_STACK"):
        command.extend(["--eb-stack", os.environ["EB_STACK"]])
    subprocess.run(command, check=True, env={**os.environ, "SOURCE_DATE_EPOCH": "0"})


@pytest.fixture(scope="module")
def sbom_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    binary = _eb_stack()
    if binary is None:
        pytest.skip("eb-stack is not on PATH")
    out = tmp_path_factory.mktemp("sbom")
    _generate(out)
    return out


def test_documents_match_a_second_run(sbom_dir: Path, tmp_path: Path) -> None:
    other = tmp_path / "again"
    _generate(other)
    for name in (
        "gpridge.cdx.json",
        "gpridge.spdx.json",
        "gpridge.spdx3.json",
        "gpridge.sbom.sha256",
        "gpr_sbom_digest.h",
    ):
        assert (sbom_dir / name).read_bytes() == (other / name).read_bytes()


def test_digest_is_the_concatenation_and_is_not_inside_the_documents(sbom_dir: Path) -> None:
    parts = [
        (sbom_dir / name).read_bytes()
        for name in ("gpridge.cdx.json", "gpridge.spdx.json", "gpridge.spdx3.json")
    ]
    digest = hashlib.sha256(b"".join(parts)).hexdigest()
    assert (sbom_dir / "gpridge.sbom.sha256").read_text(encoding="utf-8").strip() == digest
    assert digest not in b"".join(parts).decode("utf-8")
    header = (sbom_dir / "gpr_sbom_digest.h").read_text(encoding="utf-8")
    assert f'"{digest}"' in header
    assert '"0"' in header


def test_every_component_has_a_purl_a_license_and_a_hash(sbom_dir: Path) -> None:
    document = json.loads((sbom_dir / "gpridge.cdx.json").read_text(encoding="utf-8"))
    assert document["bomFormat"] == "CycloneDX"
    assert document["specVersion"] == "1.6"
    assert "timestamp" not in document["metadata"]
    for component in document["components"]:
        assert component["purl"]
        assert component["licenses"]
        assert component["hashes"]
    spdx = json.loads((sbom_dir / "gpridge.spdx.json").read_text(encoding="utf-8"))
    assert spdx["spdxVersion"] == "SPDX-2.3"
    assert spdx["creationInfo"]["created"].endswith("Z")
    spdx3 = json.loads((sbom_dir / "gpridge.spdx3.json").read_text(encoding="utf-8"))
    assert spdx3["@context"] == "https://spdx.org/rdf/3.0.1/spdx-context.jsonld"


def test_every_meson_dependency_is_in_the_sbom(sbom_dir: Path) -> None:
    names = _meson_names((ROOT / "meson.build").read_text(encoding="utf-8"))
    assert names, "meson.build has dependency() or subproject() calls"
    text = (sbom_dir / "gpridge.cdx.json").read_text(encoding="utf-8")
    missing = [name for name in names if name not in text]
    assert not missing, missing


def test_spdx_documents_have_the_required_shape(sbom_dir: Path) -> None:
    """Shape checks that do not need the upstream schema documents."""
    spdx = json.loads((sbom_dir / "gpridge.spdx.json").read_text(encoding="utf-8"))
    for key in (
        "SPDXID",
        "spdxVersion",
        "name",
        "dataLicense",
        "documentNamespace",
        "creationInfo",
        "packages",
        "relationships",
    ):
        assert key in spdx
    assert spdx["dataLicense"] == "CC0-1.0"
    assert spdx["SPDXID"].startswith("SPDXRef-")
    for package in spdx["packages"]:
        assert package["SPDXID"].startswith("SPDXRef-")
        assert package["name"]
        assert package["downloadLocation"]
        assert package["checksums"]
    spdx3 = json.loads((sbom_dir / "gpridge.spdx3.json").read_text(encoding="utf-8"))
    graph = spdx3["@graph"]
    assert isinstance(graph, list) and graph
    assert any(node.get("type") == "SpdxDocument" or "SpdxDocument" in str(node.get("@type", "")) for node in graph)


def test_registry_accessor_is_the_only_inventory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A registry answer is serialized, and the tree is not scanned again."""
    if _eb_stack() is None:
        pytest.skip("eb-stack is not on PATH")
    import importlib.util
    import sys
    import types

    provenance = types.ModuleType("gpr_optim.provenance")
    provenance.component_registry = lambda: {
        "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "components": [
            {
                "name": "eigen",
                "version": "3.4.0",
                "purl": "pkg:generic/eigen@3.4.0",
                "license": "MPL-2.0",
                "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                "build_options": {"use_openblas": False},
                "inputs": ["wraps/eigen.wrap"],
            }
        ],
    }
    monkeypatch.setitem(sys.modules, "gpr_optim.provenance", provenance)
    path = ROOT / "python" / "gpr_optim" / "component_registry.py"
    spec = importlib.util.spec_from_file_location("gpr_component_registry_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out = tmp_path / "docs"
    source = module.write_documents(
        root=ROOT,
        name="gpr_optim",
        version="0.7.0",
        license_text="MIT",
        epoch="0",
        eb_stack=os.environ.get("EB_STACK", "eb-stack"),
        out_dir=out,
    )
    assert source == "config-provenance"
    document = json.loads((out / "inventory.cdx.json").read_text(encoding="utf-8"))
    purls = [component["purl"] for component in document["components"]]
    assert "pkg:generic/eigen@3.4.0" in purls
    assert not any("pixi" in purl for purl in purls)
    rendered = json.dumps(document)
    assert "config-provenance sha256=aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" in rendered


def test_python_fallback_reads_the_same_digest(sbom_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GPRIDGE_SBOM_DIR", str(sbom_dir))
    sys.path.insert(0, str(ROOT / "python"))
    try:
        from gpr_optim.build_info import build_info

        info = build_info()
    finally:
        sys.path.pop(0)
    assert info["source"] == "gpridge-internal-fallback"
    assert info["sbom_sha256"] == (sbom_dir / "gpridge.sbom.sha256").read_text(encoding="utf-8").strip()
    assert info["dependencies"]
