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
        assert component["licenses"][0]["expression"]
        artifact = next(
            (
                item["value"]
                for item in component.get("properties") or []
                if item["name"] == "gpridge:artifact-path"
            ),
            None,
        )
        if artifact is None:
            assert not component.get("hashes")
            continue
        if artifact.startswith(("/usr/", "/lib/")):
            assert (
                hashlib.sha256(Path(artifact).read_bytes()).hexdigest()
                == component["hashes"][0]["content"]
            )
        identity = f"{component['name']}@{component['version']}".encode()
        assert component["hashes"][0]["content"] != hashlib.sha256(identity).hexdigest()


def test_full_build_has_all_internal_and_static_components(sbom_dir: Path) -> None:
    document = json.loads((sbom_dir / "gpridge.cdx.json").read_text())
    components = {item["name"]: item for item in document["components"]}
    expected = {
        "ira",
        "tomlplusplus",
        "rgsaddle-headers",
        "gpulite",
        "Eigen3",
        "eindir-core",
        "rgsaddle",
        "dlpk",
    }
    assert expected <= components.keys()
    assert all(item["licenses"][0]["expression"] for item in components.values())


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


def test_scrub_replaces_a_nested_build_root_before_its_source_root(
    tmp_path: Path,
) -> None:
    module = _generator_module()
    source = tmp_path / "source"
    build = source / "build"
    source.mkdir()
    build.mkdir()
    assert module.scrub(str(build / "libfoo.a"), source, build) == "/build/libfoo.a"
    assert module.scrub(str(source / "builds" / "libfoo.a"), source, build) == (
        "/source/builds/libfoo.a"
    )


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


def _load_build_info():
    sys.path.insert(0, str(ROOT / "python"))
    sys.modules.pop("gpr_optim", None)
    sys.modules.pop("gpr_optim.build_info", None)
    sys.modules.pop("gpr_optim.component_registry", None)
    return importlib.import_module("gpr_optim.build_info")


def test_build_info_rejects_a_mismatched_embedded_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_minimal_documents(tmp_path)
    try:
        module = _load_build_info()
        monkeypatch.delenv("GPRIDGE_SBOM_DIR", raising=False)
        monkeypatch.setattr(module, "sbom_directories", lambda *_a, **_k: [tmp_path])
        monkeypatch.setattr(
            module, "_core_build_info", lambda: {"sbom_sha256": "0" * 64}
        )
        with pytest.raises(module.SbomLookupError, match="does not match"):
            module.read_build_info()
    finally:
        sys.path.pop(0)


def test_python_fallback_reads_the_primary_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = _write_minimal_documents(tmp_path)
    monkeypatch.setenv("GPRIDGE_SBOM_DIR", str(tmp_path))
    try:
        module = _load_build_info()
        # The source-tree extension may embed a digest from a different build.
        # This test exercises the Python-only fallback, not cross-build digest
        # validation (covered by the preceding test).
        monkeypatch.setattr(module, "_core_build_info", lambda: None)
        import gpr_optim.component_registry as registry

        monkeypatch.setattr(registry, "find_accessor", lambda: None)
        info = module.read_build_info()
    finally:
        sys.path.pop(0)
    assert info["source"] == "gpridge-internal-fallback"
    assert info["sbom_sha256"] == digest


def _write_info(directory: Path, dependencies: list) -> Path:
    info = directory / "meson-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "intro-dependencies.json").write_text(json.dumps(dependencies))
    (info / "intro-projectinfo.json").write_text(json.dumps({"version": "1"}))
    (info / "intro-compilers.json").write_text(json.dumps({}))
    (info / "intro-buildoptions.json").write_text(json.dumps([]))
    return info


def _fake_source(directory: Path) -> Path:
    source = directory / "source"
    source.mkdir()
    (source / "meson.build").write_text("project('fixture')\n")
    return source


def _component_properties(document: dict) -> dict[str, str]:
    return {
        item["name"]: item["value"]
        for item in document["metadata"]["component"]["properties"]
    }


def _generate_case(tmp_path: Path, dependencies: list) -> Path:
    source = _fake_source(tmp_path)
    info = _write_info(tmp_path / "build", dependencies)
    output = tmp_path / "out"
    _generate(
        output,
        info,
        source_root=source,
        environment={**os.environ, "SOURCE_DATE_EPOCH": "0"},
    )
    return output


def _library_hashes(document_dir: Path) -> dict[str, str]:
    spdx = json.loads((document_dir / "gpridge.spdx.json").read_text())
    found: dict[str, str] = {}
    for item in spdx["files"]:
        assert not str(item["fileName"]).startswith("/")
        assert "://" not in item["fileName"]
        found[Path(item["fileName"]).name] = item["checksums"][0]["checksumValue"]
    return found


def test_mpfr_uses_libmpfr_and_records_libgmp(tmp_path: Path) -> None:
    libdir = tmp_path / "lib"
    libdir.mkdir()
    gmp = b"gmp-contents"
    mpfr = b"mpfr-contents"
    (libdir / "libgmp.so").write_bytes(gmp)
    (libdir / "libmpfr.so").write_bytes(mpfr)
    output = _generate_case(
        tmp_path,
        [
            {
                "name": "mpfr",
                "version": "4.2.1",
                "link_args": [f"-L{libdir}", "-lmpfr", "-lgmp"],
            }
        ],
    )
    document = json.loads((output / "gpridge.cdx.json").read_text())
    component = document["components"][0]
    assert component["name"] == "mpfr"
    assert component["hashes"][0]["content"] == hashlib.sha256(mpfr).hexdigest()
    files = _library_hashes(output)
    assert files["libmpfr.so"] == hashlib.sha256(mpfr).hexdigest()
    assert files["libgmp.so"] == hashlib.sha256(gmp).hexdigest()


def test_hdf5_uses_libhdf5_and_records_sz_and_aec(tmp_path: Path) -> None:
    libdir = tmp_path / "lib"
    libdir.mkdir()
    blobs = {
        "libaec.so": b"aec-contents",
        "libhdf5.so": b"hdf5-contents",
        "libsz.so": b"sz-contents",
    }
    for name, blob in blobs.items():
        (libdir / name).write_bytes(blob)
    output = _generate_case(
        tmp_path,
        [
            {
                "name": "hdf5",
                "version": "1.10.10",
                "link_args": [f"-L{libdir}", "-lhdf5", "-lsz", "-laec"],
            }
        ],
    )
    document = json.loads((output / "gpridge.cdx.json").read_text())
    component = document["components"][0]
    assert (
        component["hashes"][0]["content"]
        == hashlib.sha256(blobs["libhdf5.so"]).hexdigest()
    )
    files = _library_hashes(output)
    assert set(files) == {"libhdf5.so", "libsz.so", "libaec.so"}
    for name, blob in blobs.items():
        assert files[name] == hashlib.sha256(blob).hexdigest()


def test_gtest_main_is_not_hashed_as_libgtest(tmp_path: Path) -> None:
    libdir = tmp_path / "lib"
    libdir.mkdir()
    gtest = b"gtest-archive"
    main = b"gtest-main-archive"
    (libdir / "libgtest.a").write_bytes(gtest)
    (libdir / "libgtest_main.a").write_bytes(main)
    output = _generate_case(
        tmp_path,
        [
            {
                "name": "gtest",
                "version": "1.14.0",
                "link_args": [f"-L{libdir}", "-lgtest"],
            },
            {
                "name": "gtest_main",
                "version": "1.14.0",
                "link_args": [f"-L{libdir}", "-lgtest_main", "-lgtest"],
            },
        ],
    )
    document = json.loads((output / "gpridge.cdx.json").read_text())
    by_name = {item["name"]: item for item in document["components"]}
    assert by_name["gtest"]["hashes"][0]["content"] == hashlib.sha256(gtest).hexdigest()
    assert (
        by_name["gtest_main"]["hashes"][0]["content"]
        == hashlib.sha256(main).hexdigest()
    )
    files = _library_hashes(output)
    assert files["libgtest.a"] == hashlib.sha256(gtest).hexdigest()
    assert files["libgtest_main.a"] == hashlib.sha256(main).hexdigest()


def test_header_only_dependency_is_recorded_without_a_hash(tmp_path: Path) -> None:
    output = _generate_case(
        tmp_path,
        [
            {
                "name": "eigen",
                "version": "3.4.0",
                "compile_args": ["-I/usr/include/eigen3"],
                "link_args": [],
                "include_directories": ["/usr/include/eigen3"],
            }
        ],
    )
    document = json.loads((output / "gpridge.cdx.json").read_text())
    assert len(document["components"]) == 1
    component = document["components"][0]
    assert component["name"] == "eigen"
    assert "hashes" not in component
    header_only = next(
        item["value"]
        for item in component["properties"]
        if item["name"] == "gpridge:header-only"
    )
    assert header_only == "true"
    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    assert spdx["files"] == []


def test_lib64_is_searched_for_a_bare_link_name(tmp_path: Path) -> None:
    import importlib.util

    libdir = tmp_path / "lib64"
    libdir.mkdir()
    (libdir / "libfoo.so").write_bytes(b"from-lib64")
    spec = importlib.util.spec_from_file_location("gen_in_tree_sbom", GENERATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert "/usr/lib64" in module.SYSTEM_LIBRARY_DIRECTORIES
    assert "/lib64" in module.SYSTEM_LIBRARY_DIRECTORIES
    resolved = module.resolve_libraries(
        {"name": "foo", "version": "1.2.3", "link_args": ["-lfoo"]},
        system_dirs=(str(libdir),),
    )
    assert [path.name for path in resolved] == ["libfoo.so"]
    assert resolved[0].read_bytes() == b"from-lib64"


def test_root_digest_covers_the_tracked_tree(sbom_dir: Path) -> None:
    document = json.loads((sbom_dir / "gpridge.cdx.json").read_text())
    root_hash = document["metadata"]["component"]["hashes"][0]["content"]
    meson_only = hashlib.sha256((ROOT / "meson.build").read_bytes()).hexdigest()
    assert root_hash != meson_only
    props = _component_properties(document)
    assert props["gpridge:source-digest-scope"] == "tracked-tree"


def test_git_commit_ignores_a_parent_repository(tmp_path: Path) -> None:
    source = ROOT / f".sbom-probe-{tmp_path.name}"
    source.mkdir()
    try:
        (source / "meson.build").write_text("project('probe')\n")
        info = _write_info(tmp_path / "build", [])
        output = tmp_path / "out"
        _generate(
            output,
            info,
            source_root=source,
            environment={**os.environ, "SOURCE_DATE_EPOCH": "0"},
        )
        document = json.loads((output / "gpridge.cdx.json").read_text())
        props = _component_properties(document)
        parent = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        assert props["gpridge:git-commit"] != parent
        assert props["gpridge:git-commit"] == project_version()
        assert props["gpridge:git-dirty"] == "false"
        assert props["gpridge:source-digest-scope"] == "meson-build"
    finally:
        shutil.rmtree(source)


def test_git_dirty_follows_tracked_edits_and_changes_the_digest(tmp_path: Path) -> None:
    source = tmp_path / "repo"
    source.mkdir()
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Rohit Goswami",
        "GIT_AUTHOR_EMAIL": "rgoswami@ieee.org",
        "GIT_COMMITTER_NAME": "Rohit Goswami",
        "GIT_COMMITTER_EMAIL": "rgoswami@ieee.org",
    }
    subprocess.run(["git", "init"], cwd=source, check=True, env=env)
    (source / "meson.build").write_text("project('t')\n")
    (source / "src.cpp").write_text("int x;\n")
    subprocess.run(["git", "add", "."], cwd=source, check=True, env=env)
    subprocess.run(["git", "commit", "-m", "init"], cwd=source, check=True, env=env)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=source,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    def generate(tag: str) -> dict[str, str]:
        info = _write_info(tmp_path / f"build-{tag}", [])
        output = tmp_path / tag
        _generate(
            output,
            info,
            source_root=source,
            environment={**os.environ, "SOURCE_DATE_EPOCH": "0"},
        )
        document = json.loads((output / "gpridge.cdx.json").read_text())
        props = _component_properties(document)
        props["hash"] = document["metadata"]["component"]["hashes"][0]["content"]
        return props

    clean = generate("clean")
    assert clean["gpridge:git-dirty"] == "false"
    assert clean["gpridge:git-commit"] == commit
    assert clean["gpridge:source-digest-scope"] == "tracked-tree"
    (source / "src.cpp").write_text("int y;\n")
    dirty = generate("dirty")
    assert dirty["gpridge:git-dirty"] == "true"
    assert dirty["gpridge:git-commit"] == commit
    assert dirty["hash"] != clean["hash"]


def test_home_root_does_not_rewrite_absolute_paths(tmp_path: Path) -> None:
    source = _fake_source(tmp_path)
    info = tmp_path / "build" / "meson-info"
    info.mkdir(parents=True)
    marker = "/opt/sbom/libfoo.so"
    (info / "intro-buildoptions.json").write_text(
        json.dumps([{"name": "prefix", "value": marker}])
    )
    for name, value in (
        ("intro-dependencies.json", []),
        ("intro-projectinfo.json", {"version": "1"}),
        ("intro-compilers.json", {}),
    ):
        (info / name).write_text(json.dumps(value))
    output = tmp_path / "out"
    _generate(
        output,
        info,
        source_root=source,
        environment={**os.environ, "SOURCE_DATE_EPOCH": "0", "HOME": "/"},
    )
    rendered = (output / "gpridge.cdx.json").read_text()
    assert marker in rendered
    assert "/home/<user>opt" not in rendered


def test_spdx3_created_by_names_an_agent_in_the_document(tmp_path: Path) -> None:
    output = _generate_case(tmp_path, [])
    document = json.loads((output / "gpridge.spdx3.json").read_text())
    graph = document["@graph"]
    agents = {
        element["spdxId"]
        for element in graph
        if element.get("type") in {"Agent", "Person", "Organization", "SoftwareAgent"}
    }
    assert agents
    referenced = []
    for element in graph:
        info = element.get("creationInfo")
        if isinstance(info, dict):
            referenced.extend(info.get("createdBy") or [])
    assert referenced
    assert set(referenced) <= agents


def test_spdx_documents_from_a_build_satisfy_the_file_and_agent_rules(
    sbom_dir: Path,
) -> None:
    spdx = json.loads((sbom_dir / "gpridge.spdx.json").read_text())
    for item in spdx.get("files") or []:
        name = item["fileName"]
        assert not name.startswith("/")
        assert not name.startswith("\\")
        assert "://" not in name
    spdx3 = json.loads((sbom_dir / "gpridge.spdx3.json").read_text())
    graph = spdx3["@graph"]
    agents = {
        element["spdxId"]
        for element in graph
        if element.get("type") in {"Agent", "Person", "Organization", "SoftwareAgent"}
    }
    for element in graph:
        info = element.get("creationInfo")
        if isinstance(info, dict):
            for ref in info.get("createdBy") or []:
                assert ref in agents


def test_prefix_share_directory_is_searched(tmp_path: Path) -> None:
    try:
        module = _load_build_info()
        origin = (
            tmp_path
            / "prefix"
            / "lib"
            / "python3"
            / "dist-packages"
            / "gpr_optim"
            / "build_info.py"
        )
        directories = module.sbom_directories(origin)
    finally:
        sys.path.pop(0)
    assert tmp_path / "prefix" / "share" / "gpridge" / "sbom" in directories
    assert Path(sys.prefix) / "share" / "gpridge" / "sbom" in directories


def test_stale_sbom_dir_falls_back_to_a_later_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale = tmp_path / "stale"
    good = tmp_path / "good"
    stale.mkdir()
    good.mkdir()
    good_digest = _write_minimal_documents(good)
    _write_minimal_documents(stale)
    (stale / "gpridge.cdx.json").write_text(
        '{"bomFormat":"CycloneDX","metadata":{"component":{"version":"0"}},'
        '"components":[{"name":"stale"}]}'
    )
    try:
        module = _load_build_info()
        monkeypatch.setenv("GPRIDGE_SBOM_DIR", str(stale))
        monkeypatch.setattr(module, "sbom_directories", lambda *_a, **_k: [stale, good])
        monkeypatch.setattr(
            module,
            "_core_build_info",
            lambda: {"sbom_sha256": good_digest, "source_date_epoch": "1"},
        )
        info = module.read_build_info()
    finally:
        sys.path.pop(0)
    assert info["sbom_sha256"] == good_digest


def test_stale_sbom_dir_without_a_fallback_names_the_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale = tmp_path / "stale"
    stale.mkdir()
    _write_minimal_documents(stale)
    try:
        module = _load_build_info()
        monkeypatch.setenv("GPRIDGE_SBOM_DIR", str(stale))
        monkeypatch.setattr(module, "sbom_directories", lambda *_a, **_k: [stale])
        monkeypatch.setattr(
            module, "_core_build_info", lambda: {"sbom_sha256": "0" * 64}
        )
        with pytest.raises(module.SbomLookupError, match="GPRIDGE_SBOM_DIR") as caught:
            module.read_build_info()
    finally:
        sys.path.pop(0)
    assert not isinstance(caught.value, ValueError)


def test_importing_build_info_returns_the_module() -> None:
    import types

    sys.path.insert(0, str(ROOT / "python"))
    try:
        sys.modules.pop("gpr_optim", None)
        sys.modules.pop("gpr_optim.build_info", None)
        import gpr_optim
        import gpr_optim.build_info

        assert isinstance(gpr_optim.build_info, types.ModuleType)
        assert callable(gpr_optim.build_info.read_build_info)
    finally:
        sys.path.pop(0)


def test_extension_exports_build_info_from_the_digest_header() -> None:
    text = (ROOT / "python" / "gpr_optim" / "_core.cpp").read_text(encoding="utf-8")
    assert '#include "gpr_sbom_digest.h"' in text
    assert '"build_info"' in text
    assert "GPR_SBOM_SHA256" in text
    assert "GPR_SOURCE_DATE_EPOCH" in text
    stub = (ROOT / "python" / "gpr_optim" / "_core.pyi").read_text(encoding="utf-8")
    assert "def build_info(" in stub


def _generator_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location("gen_in_tree_sbom", GENERATOR)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_missing_in_tree_library_is_an_error_not_a_system_hash(tmp_path: Path) -> None:
    module = _generator_module()
    build_lib = tmp_path / "build" / "subprojects" / "minimage"
    build_lib.mkdir(parents=True)
    system = tmp_path / "system"
    system.mkdir()
    (system / "libminimage.so").write_bytes(b"system-copy")
    dependency = {
        "name": "minimage",
        "version": "0.2.0",
        "type": "internal",
        "link_args": ["-L" + str(build_lib), "-lminimage"],
    }
    with pytest.raises(module.InTreeArtifactMissing, match="minimage"):
        module.collect_components(
            [dependency],
            _fake_source(tmp_path),
            tmp_path / "build",
            system_dirs=(str(system),),
        )


def test_missing_in_tree_archive_is_an_error(tmp_path: Path) -> None:
    module = _generator_module()
    archive = tmp_path / "build" / "subprojects" / "minimage" / "libminimage.a"
    system = tmp_path / "usr" / "lib"
    system.mkdir(parents=True)
    (system / "libminimage.so").write_bytes(b"system-copy")
    dependency = {
        "name": "minimage",
        "version": "0.2.0",
        "type": "internal",
        "link_args": [str(archive)],
    }
    with pytest.raises(module.InTreeArtifactMissing, match="libminimage.a"):
        module.collect_components(
            [dependency],
            _fake_source(tmp_path),
            tmp_path / "build",
            system_dirs=(str(system),),
        )


def test_present_in_tree_library_is_not_replaced_by_the_system_copy(
    tmp_path: Path,
) -> None:
    build_lib = tmp_path / "build" / "subprojects" / "minimage"
    build_lib.mkdir(parents=True)
    in_tree = build_lib / "libminimage.a"
    in_tree.write_bytes(b"in-tree-minimage")
    system = tmp_path / "system"
    system.mkdir()
    (system / "libminimage.so").write_bytes(b"system-copy")
    output = _generate_case(
        tmp_path,
        [
            {
                "name": "minimage",
                "version": "0.2.0",
                "type": "internal",
                "link_args": ["-L" + str(build_lib), "-lminimage"],
            }
        ],
    )
    document = json.loads((output / "gpridge.cdx.json").read_text())
    component = document["components"][0]
    assert (
        component["hashes"][0]["content"]
        == hashlib.sha256(b"in-tree-minimage").hexdigest()
    )
    origin = next(
        item["value"]
        for item in component["properties"]
        if item["name"] == "gpridge:artifact-origin"
    )
    assert origin == "in-tree"
    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    package = next(item for item in spdx["packages"] if item["name"] == "minimage")
    assert package["comment"] == "artifact-origin: in-tree"


def test_system_library_records_its_origin(tmp_path: Path) -> None:
    libdir = tmp_path / "lib"
    libdir.mkdir()
    blob = b"system-lapack"
    (libdir / "liblapack.so").write_bytes(blob)
    output = _generate_case(
        tmp_path,
        [
            {
                "name": "lapack",
                "version": "3.12.0",
                "type": "pkgconfig",
                "link_args": [str(libdir / "liblapack.so")],
            }
        ],
    )
    document = json.loads((output / "gpridge.cdx.json").read_text())
    component = document["components"][0]
    origin = next(
        item["value"]
        for item in component["properties"]
        if item["name"] == "gpridge:artifact-origin"
    )
    assert origin == "system"
    assert component["hashes"][0]["content"] == hashlib.sha256(blob).hexdigest()


def test_manifest_missing_file_names_the_dependency(tmp_path: Path) -> None:
    module = _generator_module()
    missing = tmp_path / "build" / "libminimage.a"
    with pytest.raises(module.InTreeArtifactMissing, match="minimage"):
        module.components_from_manifest(
            [{"name": "minimage", "version": "0.2.0", "path": str(missing)}],
            _fake_source(tmp_path),
            tmp_path / "build",
        )


def test_manifest_components_are_present_in_all_sbom_formats(tmp_path: Path) -> None:
    source = _fake_source(tmp_path)
    build = tmp_path / "build"
    info = _write_info(build, [])
    library = build / "libmanifest.a"
    library.write_bytes(b"manifest-library")
    manifest = build / "sbom-in-tree-libraries.json"
    manifest.write_text(
        json.dumps(
            [{"name": "manifest-lib", "version": "1.2.3", "path": str(library)}]
        )
    )
    output = tmp_path / "out"
    output.mkdir()
    subprocess.run(
        [
            sys.executable,
            str(GENERATOR),
            "--source-root",
            str(source),
            "--meson-info",
            str(info),
            "--name",
            "fixture",
            "--version",
            "1",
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
            "--in-tree-manifest",
            str(manifest),
        ],
        check=True,
    )
    cdx = json.loads((output / "gpridge.cdx.json").read_text())
    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    spdx3 = json.loads((output / "gpridge.spdx3.json").read_text())
    assert {item["name"] for item in cdx["components"]} == {"manifest-lib"}
    assert "manifest-lib" in {item["name"] for item in spdx["packages"]}
    assert "manifest-lib" in {
        item["name"] for item in spdx3["@graph"] if "name" in item
    }


def test_write_if_changed_preserves_generated_mtime(tmp_path: Path) -> None:
    module = _generator_module()
    output = tmp_path / "generated"
    module.write_if_changed(output, b"stable")
    before = output.stat().st_mtime_ns
    module.write_if_changed(output, b"stable")
    assert output.stat().st_mtime_ns == before
    module.write_if_changed(output, b"changed")
    assert output.read_bytes() == b"changed"


def test_clean_parallel_builds_hash_in_tree_libraries(tmp_path: Path) -> None:
    if shutil.which("meson") is None or shutil.which("ninja") is None:
        pytest.skip("meson and ninja are required")
    jobs = os.cpu_count() or 1
    epoch = {"SOURCE_DATE_EPOCH": "123456789", **os.environ}
    digests: list[bytes] = []
    last_build: Path | None = None
    for index in range(5):
        build = tmp_path / f"clean-{index}"
        subprocess.run(
            [
                "meson",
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
            env=epoch,
        )
        # Build the generator output first. Its order-only edge pulls in
        # every in-tree library, so a clean parallel run cannot hash a
        # system copy. -j64 is one of the repeats.
        parallel = "64" if index == 4 else str(jobs)
        subprocess.run(
            ["ninja", "-C", str(build), "-j", parallel, "gpridge.cdx.json"],
            check=True,
            env=epoch,
        )
        digests.append((build / "gpridge.cdx.json").read_bytes())
        last_build = build
    assert len(set(digests)) == 1
    assert last_build is not None
    ninja_text = (last_build / "build.ninja").read_text(
        encoding="utf-8", errors="replace"
    )
    sbom_edge = next(
        line
        for line in ninja_text.splitlines()
        if line.startswith("build gpridge.cdx.json ")
    )
    assert "libminimage" in sbom_edge
    manifest = json.loads(
        (last_build / "sbom-in-tree-libraries.json").read_text(encoding="utf-8")
    )
    document = json.loads(digests[0])
    by_name = {item["name"]: item for item in document["components"]}
    assert "minimage" in by_name
    assert "rgpot" in by_name
    for entry in manifest:
        component = by_name[entry["name"]]
        library = Path(entry["path"])
        assert library.is_file()
        assert library.resolve().is_relative_to(last_build.resolve())
        digest = hashlib.sha256(library.read_bytes()).hexdigest()
        assert component["hashes"][0]["content"] == digest
        origin = next(
            item["value"]
            for item in component["properties"]
            if item["name"] == "gpridge:artifact-origin"
        )
        assert origin == "in-tree"
