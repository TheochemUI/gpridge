"""Build- and recipe-level SBOM integration tests."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "scripts" / "gen_in_tree_sbom.py"
sys.path.insert(0, str(ROOT / "scripts"))
try:
    from project_version import project_version
finally:
    sys.path.pop(0)


def _eb_stack() -> str | None:
    chosen = os.environ.get("EB_STACK", "eb-stack")
    if Path(chosen).is_file():
        binary = chosen
    else:
        binary = shutil.which(chosen)
    if binary is None:
        return None
    probe = subprocess.run(
        [binary, "package", "inspect", "--help"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return binary if probe.returncode == 0 else None


def _generate(out: Path, meson_info: Path | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(GENERATOR),
        "--source-root",
        str(ROOT),
        "--name",
        "gpr_optim",
        "--version",
        project_version(),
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
    if meson_info is not None:
        command.extend(["--meson-info", str(meson_info)])
    subprocess.run(command, check=True, env={**os.environ, "SOURCE_DATE_EPOCH": "0"})


def test_generator_uses_project_version_and_forwards_meson_info(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: list[str] = []

    def record(command: list[str], **_kwargs: object) -> None:
        captured.extend(command)

    monkeypatch.setattr(subprocess, "run", record)
    meson_info = tmp_path / "meson-info"
    _generate(tmp_path / "out", meson_info)
    assert captured[captured.index("--version") + 1] == project_version()
    assert captured[captured.index("--meson-info") + 1] == str(meson_info)


@pytest.fixture(scope="module")
def sbom_build(
    tmp_path_factory: pytest.TempPathFactory
) -> Path:
    meson = shutil.which("meson")
    if meson is None:
        pytest.skip("meson is required to inspect resolved SBOM dependencies")
    build = tmp_path_factory.mktemp("sbom-build")
    environment = {**os.environ, "CC": "gcc", "CXX": "g++"}
    subprocess.run(
        [
            meson,
            "setup",
            str(build),
            str(ROOT),
            "-Dsbom=enabled",
            "-Dwith_tests=false",
            "-Dwith_python=false",
            "-Dwith_drivers=disabled",
            "-Duse_hdf5=false",
        ],
        check=True,
        env=environment,
    )
    subprocess.run([meson, "compile", "-C", str(build)], check=True, env=environment)
    return build


@pytest.fixture(scope="module")
def sbom_dir(tmp_path_factory: pytest.TempPathFactory, sbom_build: Path) -> Path:
    out = tmp_path_factory.mktemp("sbom")
    _generate(out, sbom_build / "meson-info")
    return out


def test_documents_match_a_second_run(sbom_dir: Path, sbom_build: Path, tmp_path: Path) -> None:
    other = tmp_path / "again"
    _generate(other, sbom_build / "meson-info")
    for name in (
        "gpridge.cdx.json",
        "gpridge.spdx.json",
        "gpridge.spdx3.json",
        "gpridge.sbom.sha256",
        "gpr_sbom_digest.h",
    ):
        assert (sbom_dir / name).read_bytes() == (other / name).read_bytes()


def test_digest_is_the_cyclonedx_hash(sbom_dir: Path) -> None:
    digest = hashlib.sha256((sbom_dir / "gpridge.cdx.json").read_bytes()).hexdigest()
    assert (sbom_dir / "gpridge.sbom.sha256").read_text(encoding="utf-8").strip() == digest
    header = (sbom_dir / "gpr_sbom_digest.h").read_text(encoding="utf-8")
    assert f'"{digest}"' in header
    assert '"0"' not in header


def _write_minimal_documents(directory: Path) -> str:
    documents = {
        "gpridge.cdx.json": {
            "bomFormat": "CycloneDX",
            "metadata": {"component": {"version": project_version()}},
            "components": [],
        },
        "gpridge.spdx.json": {"spdxVersion": "SPDX-2.3"},
        "gpridge.spdx3.json": {"@graph": []},
    }
    for name, document in documents.items():
        (directory / name).write_text(
            json.dumps(document, sort_keys=True), encoding="utf-8"
        )
    return hashlib.sha256((directory / "gpridge.cdx.json").read_bytes()).hexdigest()


def test_build_info_rejects_a_mismatched_embedded_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_minimal_documents(tmp_path)
    sys.path.insert(0, str(ROOT / "python"))
    try:
        sys.modules.pop("gpr_optim", None)
        sys.modules.pop("gpr_optim.build_info", None)
        module = importlib.import_module("gpr_optim.build_info")
        monkeypatch.setenv("GPRIDGE_SBOM_DIR", str(tmp_path))
        monkeypatch.setattr(module, "_core_build_info", lambda: {"sbom_sha256": "0" * 64})
        with pytest.raises(ValueError, match="does not match"):
            module.build_info()
    finally:
        sys.path.pop(0)


def test_every_component_has_a_purl_a_license_and_a_hash(sbom_dir: Path) -> None:
    document = json.loads((sbom_dir / "gpridge.cdx.json").read_text(encoding="utf-8"))
    assert document["bomFormat"] == "CycloneDX"
    assert document["specVersion"] == "1.5"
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


def test_sbom_uses_resolved_meson_dependency_versions(
    sbom_build: Path, tmp_path: Path
) -> None:
    out = tmp_path / "resolved"
    _generate(out, sbom_build / "meson-info")
    dependencies = json.loads(
        (sbom_build / "meson-info" / "intro-dependencies.json").read_text(
            encoding="utf-8"
        )
    )
    resolved = {
        dependency["name"]: dependency["version"]
        for dependency in dependencies
        if dependency.get("version")
    }
    components = {
        component["name"]: component["version"]
        for component in json.loads(
            (out / "gpridge.cdx.json").read_text(encoding="utf-8")
        )["components"]
    }
    for name, version in resolved.items():
        assert components[name] == version


def test_documents_do_not_contain_host_paths_or_usernames(sbom_dir: Path) -> None:
    rendered = "\n".join(
        (sbom_dir / name).read_text(encoding="utf-8")
        for name in ("gpridge.cdx.json", "gpridge.spdx.json", "gpridge.spdx3.json")
    )
    assert str(ROOT) not in rendered
    assert str(Path.home()) not in rendered
    for username in {os.environ.get("USER"), os.environ.get("USERNAME")} - {None, ""}:
        assert username not in rendered


def test_library_embeds_the_generated_sbom_digest(sbom_build: Path) -> None:
    libraries = list(sbom_build.rglob("libgpr_optim.so")) + list(
        sbom_build.rglob("libgpr_optim.dylib")
    )
    assert len(libraries) == 1
    digest = (sbom_build / "gpridge.sbom.sha256").read_text(
        encoding="utf-8"
    ).strip()
    strings = subprocess.run(
        ["strings", str(libraries[0])],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert f"GPR_SBOM_SHA256={digest}" in strings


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


def test_recipe_sbom_uses_package_inspect_when_available(sbom_build: Path) -> None:
    binary = _eb_stack()
    if binary is None:
        pytest.skip("eb-stack package inspect is not on PATH")
    recipe = sbom_build / "gpridge.recipe.cdx.json"
    digest = sbom_build / "gpridge.recipe.sbom.sha256"
    assert recipe.is_file() and digest.is_file()
    assert hashlib.sha256(recipe.read_bytes()).hexdigest() == digest.read_text().strip()


def test_python_fallback_reads_the_same_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = _write_minimal_documents(tmp_path)
    monkeypatch.setenv("GPRIDGE_SBOM_DIR", str(tmp_path))
    sys.path.insert(0, str(ROOT / "python"))
    try:
        sys.modules.pop("gpr_optim", None)
        sys.modules.pop("gpr_optim.build_info", None)
        from gpr_optim.build_info import build_info

        info = build_info()
    finally:
        sys.path.pop(0)
    assert info["source"] == "gpridge-internal-fallback"
    assert info["sbom_sha256"] == digest
