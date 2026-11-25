"""Build SBOM and provenance integration tests."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

import pytest

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "scripts" / "gen_in_tree_sbom.py"
sys.path.insert(0, str(ROOT / "scripts"))
try:
    from project_version import project_version
finally:
    sys.path.pop(0)


def _meson_setup(build: Path, mode: str) -> None:
    subprocess.run(
        [
            "meson",
            "setup",
            str(build),
            str(ROOT),
            f"-Dsbom={mode}",
            "-Dwith_tests=false",
            "-Dwith_python=false",
            "-Dwith_drivers=disabled",
            "-Duse_hdf5=false",
        ],
        check=True,
    )


@pytest.mark.parametrize("mode", ["disabled", "auto", "enabled"])
def test_all_sbom_modes_configure(tmp_path: Path, mode: str) -> None:
    build = tmp_path / mode
    _meson_setup(build, mode)
    header = build / "gpr_sbom_digest.h"
    if mode == "disabled":
        assert header.is_file()
        assert '#define GPR_SBOM_SHA256 ""' in header.read_text(encoding="utf-8")
    else:
        targets = subprocess.run(
            ["meson", "introspect", "--targets", str(build)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        assert '"name": "gpridge-sbom"' in targets


def test_develop_sources_and_abi_are_preserved() -> None:
    build = (ROOT / "meson.build").read_text(encoding="utf-8")
    for source in (
        "gpr/ml/gp/DevicePosterior.cpp",
        "gpr/linalg/KokkosMolecularPosterior.cpp",
        "gpr/linalg/KokkosMolecularPosterior.cu",
    ):
        assert source in build
    header = (ROOT / "gpr" / "capi" / "gpr_optim_c.h").read_text(encoding="utf-8")
    minor = re.search(r"GPR_C_ABI_MINOR\s+(\d+)", header)
    assert minor is not None
    assert f"c_abi_minor={minor.group(1)}" in build
    assert re.search(r"'--abi-minor',\s*'" + minor.group(1) + r"'", build)


def test_python_modules_and_sboms_are_installed() -> None:
    python_meson = (ROOT / "python" / "meson.build").read_text(encoding="utf-8")
    assert "'gpr_optim/build_info.py'" in python_meson
    assert "'gpr_optim/component_registry.py'" in python_meson
    assert "install_python_sbom.py" in python_meson


def test_python_sbom_install_script(sbom_build: Path, tmp_path: Path) -> None:
    destination = Path("/usr/lib/python3/dist-packages/gpr_optim/sbom")
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "install_python_sbom.py"),
            str(sbom_build),
            str(destination),
        ],
        check=True,
        env={**os.environ, "DESTDIR": str(tmp_path)},
    )
    installed = tmp_path / destination.relative_to(destination.anchor)
    for name in (
        "gpridge.cdx.json",
        "gpridge.spdx.json",
        "gpridge.spdx3.json",
        "gpridge.sbom.sha256",
    ):
        assert (installed / name).read_bytes() == (sbom_build / name).read_bytes()


@pytest.fixture(scope="module")
def sbom_build(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if shutil.which("meson") is None:
        pytest.skip("meson is required")
    build = tmp_path_factory.mktemp("sbom-build")
    _meson_setup(build, "enabled")
    subprocess.run(["meson", "compile", "-C", str(build), "gpridge-sbom"], check=True)
    return build


def _generate(
    output: Path,
    meson_info: Path,
    *,
    source_root: Path = ROOT,
    environment: dict[str, str] | None = None,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(GENERATOR),
            "--source-root",
            str(source_root),
            "--meson-info",
            str(meson_info),
            "--name",
            "gpr_optim",
            "--version",
            project_version(),
            "--license",
            "MIT",
            "--cdx",
            str(output / "gpridge.cdx.json"),
            "--spdx",
            str(output / "gpridge.spdx.json"),
            "--spdx3",
            str(output / "gpridge.spdx3.json"),
            "--sha",
            str(output / "gpridge.sbom.sha256"),
            "--header",
            str(output / "gpr_sbom_digest.h"),
        ],
        check=True,
        env=environment,
    )


@pytest.fixture(scope="module")
def sbom_dir(tmp_path_factory: pytest.TempPathFactory, sbom_build: Path) -> Path:
    output = tmp_path_factory.mktemp("sbom-output")
    _generate(
        output,
        sbom_build / "meson-info",
        environment={**os.environ, "SOURCE_DATE_EPOCH": "123456789"},
    )
    return output


def test_documents_are_byte_deterministic(
    sbom_dir: Path, sbom_build: Path, tmp_path: Path
) -> None:
    other = tmp_path / "again"
    _generate(
        other,
        sbom_build / "meson-info",
        environment={**os.environ, "SOURCE_DATE_EPOCH": "123456789"},
    )
    for name in (
        "gpridge.cdx.json",
        "gpridge.spdx.json",
        "gpridge.spdx3.json",
        "gpridge.sbom.sha256",
        "gpr_sbom_digest.h",
    ):
        assert (sbom_dir / name).read_bytes() == (other / name).read_bytes()


def test_primary_digest_is_the_cyclonedx_hash(sbom_dir: Path) -> None:
    digest = hashlib.sha256((sbom_dir / "gpridge.cdx.json").read_bytes()).hexdigest()
    assert (sbom_dir / "gpridge.sbom.sha256").read_text().strip() == digest
    header = (sbom_dir / "gpr_sbom_digest.h").read_text(encoding="utf-8")
    assert f'"{digest}"' in header
    assert '"123456789"' in header


def test_cyclonedx_identity_and_artifact_hashes(sbom_dir: Path) -> None:
    document = json.loads((sbom_dir / "gpridge.cdx.json").read_text())
    assert re.fullmatch(
        r"urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-"
        r"[89ab][0-9a-f]{3}-[0-9a-f]{12}",
        document["serialNumber"],
    )
    for component in document["components"]:
        assert component["version"].lower() != "unknown"
        assert component.get("licenses") is None
        artifact = next(
            item["value"]
            for item in component["properties"]
            if item["name"] == "gpridge:artifact-path"
        )
        if artifact.startswith(("/usr/", "/lib/")):
            assert (
                hashlib.sha256(Path(artifact).read_bytes()).hexdigest()
                == component["hashes"][0]["content"]
            )
        identity = f"{component['name']}@{component['version']}".encode()
        assert component["hashes"][0]["content"] != hashlib.sha256(identity).hexdigest()


def test_documents_do_not_leak_host_paths_or_over_scrub_usernames(
    sbom_build: Path, tmp_path: Path
) -> None:
    fake_source = tmp_path / "source-ann"
    fake_source.mkdir()
    (fake_source / "meson.build").write_text("project('fixture')\n")
    info = tmp_path / "build-ann" / "meson-info"
    info.mkdir(parents=True)
    (info / "intro-buildoptions.json").write_text(
        json.dumps(
            [
                {
                    "name": "fixture",
                    "value": [
                        str(fake_source),
                        str(info.parent),
                        str(Path.home()),
                        "/srv/ann/cache",
                        "banner",
                        "annotation",
                    ],
                }
            ]
        )
    )
    for name, value in (
        ("intro-dependencies.json", []),
        ("intro-projectinfo.json", {"version": "1"}),
        ("intro-compilers.json", {}),
    ):
        (info / name).write_text(json.dumps(value))
    output = tmp_path / "scrubbed"
    _generate(
        output,
        info,
        source_root=fake_source,
        environment={
            **os.environ,
            "SOURCE_DATE_EPOCH": "0",
            "USER": "ann",
            "USERNAME": "ann",
        },
    )
    rendered = "\n".join(
        (output / name).read_text()
        for name in ("gpridge.cdx.json", "gpridge.spdx.json", "gpridge.spdx3.json")
    )
    assert str(fake_source) not in rendered
    assert str(info.parent) not in rendered
    assert str(Path.home()) not in rendered
    assert "/srv/<user>/cache" in rendered
    assert "banner" in rendered
    assert "annotation" in rendered


@pytest.fixture(scope="module")
def official_schemas() -> dict[str, dict]:
    pytest.importorskip("jsonschema")
    urls = {
        "cyclonedx": (
            "https://raw.githubusercontent.com/CycloneDX/specification/"
            "master/schema/bom-1.5.schema.json"
        ),
        "spdx2": (
            "https://raw.githubusercontent.com/spdx/spdx-spec/"
            "v2.3/schemas/spdx-schema.json"
        ),
        "spdx3": "https://spdx.org/schema/3.0.1/spdx-json-schema.json",
    }
    return {
        name: json.loads(urlopen(url, timeout=30).read()) for name, url in urls.items()
    }


@pytest.mark.parametrize(
    ("document_name", "schema_name"),
    [
        ("gpridge.cdx.json", "cyclonedx"),
        ("gpridge.spdx.json", "spdx2"),
        ("gpridge.spdx3.json", "spdx3"),
    ],
)
def test_documents_validate_against_official_json_schemas(
    sbom_dir: Path,
    official_schemas: dict[str, dict],
    document_name: str,
    schema_name: str,
) -> None:
    import jsonschema

    document = json.loads((sbom_dir / document_name).read_text())
    jsonschema.validate(document, official_schemas[schema_name])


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
        (directory / name).write_text(json.dumps(document, sort_keys=True))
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
        monkeypatch.setattr(
            module, "_core_build_info", lambda: {"sbom_sha256": "0" * 64}
        )
        with pytest.raises(ValueError, match="does not match"):
            module.build_info()
    finally:
        sys.path.pop(0)


def test_python_fallback_reads_the_primary_digest(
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
