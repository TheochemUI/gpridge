"""Build SBOM and provenance integration tests."""

from __future__ import annotations

import ast
import hashlib
import importlib
import json
import os
import re
import shlex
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


def _meson_setup(
    build: Path,
    mode: str,
    *,
    drivers: str = "disabled",
    python: str = "false",
    extra: tuple[str, ...] = (),
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [
            "meson",
            "setup",
            str(build),
            str(ROOT),
            f"-Dsbom={mode}",
            "-Dwith_tests=false",
            f"-Dwith_python={python}",
            f"-Dwith_drivers={drivers}",
            "-Duse_hdf5=false",
            *extra,
        ],
        env=env,
        capture_output=True,
        check=False,
        text=True,
    )
    if check and result.returncode != 0:
        pytest.fail(f"meson setup failed\n{result.stdout}\n{result.stderr}")
    return result


def _target_names(build: Path) -> str:
    return subprocess.run(
        ["meson", "introspect", "--targets", str(build)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def test_disabled_sbom_configure_writes_an_empty_digest(tmp_path: Path) -> None:
    build = tmp_path / "disabled"
    _meson_setup(build, "disabled")
    header = build / "gpr_sbom_digest.h"
    assert header.is_file()
    assert '#define GPR_SBOM_SHA256 ""' in header.read_text(encoding="utf-8")
    assert '"name": "gpridge-sbom"' not in _target_names(build)


def _path_without_license_expression(directory: Path) -> dict[str, str]:
    """An environment whose ``python3`` on PATH cannot import license_expression."""
    blocked = directory / "blocked"
    blocked.mkdir()
    (blocked / "license_expression.py").write_text(
        "raise ImportError('license_expression is blocked')\n"
    )
    bindir = directory / "bin"
    bindir.mkdir()
    shim = bindir / "python3"
    shim.write_text(
        f"#!/bin/sh\nPYTHONPATH='{blocked}' exec '{sys.executable}' \"$@\"\n"
    )
    shim.chmod(0o755)
    return {**os.environ, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}"}


def test_auto_sbom_configures_disabled_without_license_expression(
    tmp_path: Path,
) -> None:
    env = _path_without_license_expression(tmp_path)
    build = tmp_path / "auto"
    result = _meson_setup(build, "auto", env=env)
    assert "-Dsbom=auto needs the license-expression Python package" in result.stdout
    assert "building without the SBOM" in result.stdout
    assert (build / "sbom-mode.txt").read_text(encoding="utf-8").strip() == "disabled"
    header = (build / "gpr_sbom_digest.h").read_text(encoding="utf-8")
    assert '#define GPR_SBOM_SHA256 ""' in header
    assert '"name": "gpridge-sbom"' not in _target_names(build)


def test_enabled_sbom_stops_configure_without_license_expression(
    tmp_path: Path,
) -> None:
    env = _path_without_license_expression(tmp_path)
    result = _meson_setup(tmp_path / "enabled", "enabled", env=env, check=False)
    assert result.returncode != 0
    assert "-Dsbom=enabled needs the license-expression Python package" in (
        result.stdout + result.stderr
    )


def _path_with_python_310(directory: Path) -> dict[str, str]:
    """An environment whose ``python3`` on PATH reports version 3.10."""
    bindir = directory / "bin"
    bindir.mkdir()
    shim = bindir / "python3"
    shim.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then echo "Python 3.10.12"; exit 0; fi\n'
        f"exec '{sys.executable}' \"$@\"\n"
    )
    shim.chmod(0o755)
    return {**os.environ, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}"}


def test_sbom_needs_the_python_that_requires_python_names(tmp_path: Path) -> None:
    env = _path_with_python_310(tmp_path)
    build = tmp_path / "auto"
    result = _meson_setup(build, "auto", env=env)
    assert "-Dsbom=auto needs Python 3.11 or newer" in result.stdout
    assert (build / "sbom-mode.txt").read_text(encoding="utf-8").strip() == "disabled"
    assert '"name": "gpridge-sbom"' not in _target_names(build)
    enabled = _meson_setup(tmp_path / "enabled", "enabled", env=env, check=False)
    assert enabled.returncode != 0
    assert "-Dsbom=enabled needs Python 3.11 or newer" in (
        enabled.stdout + enabled.stderr
    )


def test_python_build_checks_licenses_with_the_meson_python(tmp_path: Path) -> None:
    env = _path_without_license_expression(tmp_path)
    build = tmp_path / "python"
    _meson_setup(build, "enabled", python="true", env=env)
    assert (build / "sbom-mode.txt").read_text(encoding="utf-8").strip() == "enabled"
    assert '"name": "gpridge-sbom"' in _target_names(build)


def _rust_toolchain(directory: Path, *, cargo: bool) -> Path:
    """A native file whose rustc reports a sysroot holding a marker cargo.

    The sysroot's ``lib`` and ``bin/rustc`` are the real toolchain's, so
    Meson's Rust checks pass. The marker cargo appends its arguments to
    ``used`` and then runs the real cargo.
    """
    rustc = shutil.which("rustc")
    real_cargo = shutil.which("cargo")
    if rustc is None or real_cargo is None:
        pytest.fail("rustc and cargo are required to configure gpridge")
    real_sysroot = subprocess.run(
        [rustc, "--print", "sysroot"], check=True, capture_output=True, text=True
    ).stdout.strip()
    sysroot = directory / "tool chain"
    (sysroot / "bin").mkdir(parents=True)
    (sysroot / "lib").symlink_to(Path(real_sysroot) / "lib")
    (sysroot / "bin" / "rustc").symlink_to(Path(real_sysroot) / "bin" / "rustc")
    if cargo:
        marker = sysroot / "bin" / "cargo"
        marker.write_text(
            f"#!/bin/sh\necho \"$@\" >> '{directory / 'used'}'\n"
            f"exec '{real_cargo}' \"$@\"\n"
        )
        marker.chmod(0o755)
    driver = directory / "rustc"
    driver.write_text(
        "#!/bin/sh\n"
        f"case \" $* \" in *' --print sysroot '*) echo '{sysroot}'; exit 0;; esac\n"
        f"exec '{rustc}' \"$@\"\n"
    )
    driver.chmod(0o755)
    native = directory / "native.ini"
    native.write_text(f"[binaries]\nrust = '{driver}'\n")
    return native


def test_cargo_wrapper_runs_the_cargo_of_the_rust_toolchain_meson_found(
    tmp_path: Path,
) -> None:
    native = _rust_toolchain(tmp_path, cargo=True)
    build = tmp_path / "build"
    _meson_setup(build, "disabled", extra=("--native-file", str(native)))
    wrapper = build / "cargo_with_cache.sh"
    chosen = tmp_path / "tool chain" / "bin"
    assert f"cargo='{chosen / 'cargo'}'" in wrapper.read_text(encoding="utf-8")
    assert f"RUSTC='{chosen / 'rustc'}'" in wrapper.read_text(encoding="utf-8")
    decoys = tmp_path / "path bin"
    decoys.mkdir()
    (decoys / "cargo").write_text("#!/bin/sh\necho decoy\nexit 3\n")
    (decoys / "cargo").chmod(0o755)
    result = subprocess.run(
        [str(wrapper), "--version"],
        env={**os.environ, "PATH": f"{decoys}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "decoy" not in result.stdout
    assert (tmp_path / "used").read_text().splitlines()[-1] == "--version"


def test_a_rust_toolchain_without_cargo_stops_configure(tmp_path: Path) -> None:
    native = _rust_toolchain(tmp_path, cargo=False)
    failed = subprocess.run(
        [
            "meson",
            "setup",
            str(tmp_path / "build"),
            str(ROOT),
            "-Dsbom=disabled",
            "-Dwith_tests=false",
            "-Dwith_python=false",
            "-Dwith_drivers=disabled",
            "-Duse_hdf5=false",
            "--native-file",
            str(native),
        ],
        capture_output=True,
        text=True,
    )
    assert failed.returncode != 0
    assert "tool chain/bin/cargo" in failed.stdout + failed.stderr


def test_auto_sbom_is_the_enabled_branch() -> None:
    # auto and enabled share one branch. The session build covers that
    # branch; this pins the condition so auto cannot grow a third path
    # without a configure of its own.
    build = (ROOT / "meson.build").read_text(encoding="utf-8")
    assert "sbom_enabled = sbom_mode != 'disabled'" in build


@pytest.mark.slow
def test_enabled_sbom_configure_exposes_the_generator(sbom_build: Path) -> None:
    assert '"name": "gpridge-sbom"' in _target_names(sbom_build)


def test_develop_sources_and_abi_are_preserved() -> None:
    build = (ROOT / "meson.build").read_text(encoding="utf-8")
    for source in (
        "gpr/ml/gp/DevicePosterior.cpp",
        "gpr/linalg/KokkosMolecularPosterior.cpp",
        "gpr/linalg/KokkosMolecularPosterior.cu",
    ):
        assert source in build
    header = (ROOT / "gpr" / "capi" / "gpridge_c.h").read_text(encoding="utf-8")
    minor = re.search(r"GPR_C_ABI_MINOR\s+(\d+)", header)
    assert minor is not None
    # The number is derived from the C header into the meson variable. The
    # pkg-config and CMake commands pass that variable, so a literal
    # c_abi_minor=N would drift from it.
    assert (
        "c_abi_header = meson.project_source_root() / 'gpr' / 'capi' / 'gpridge_c.h'"
        in build
    )
    assert "elif line.startswith('#define GPR_C_ABI_MINOR ')" in build
    assert "'c_abi_minor=' + c_abi_minor" in build
    assert re.search(r"'--abi-minor',\s*c_abi_minor\b", build)
    assert not re.search(rf"(?m)^c_abi_minor = {minor.group(1)}$", build)
    assert f"'c_abi_minor={minor.group(1)}'" not in build
    assert not re.search(r"'--abi-minor',\s*'" + minor.group(1) + r"'", build)


def test_python_modules_and_sboms_are_installed() -> None:
    python_meson = (ROOT / "python" / "meson.build").read_text(encoding="utf-8")
    assert "'gpridge/build_info.py'" in python_meson
    assert "component_registry.py" not in python_meson
    assert "'python-package-sbom'" in python_meson
    assert "python_sbom_dir = py.get_install_dir() / 'gpridge' / 'sbom'" in python_meson
    assert "install_python_sbom.py" not in python_meson


def test_meson_sbom_target_excludes_stress_tests_and_allows_a_clean_build() -> None:
    tests_meson = (ROOT / "tests" / "meson.build").read_text(encoding="utf-8")
    block = tests_meson[tests_meson.index("'test_build_sbom'") :]
    block = block[: block.index("else")]
    assert re.search(r"'-m',\s*'not slow'", block)
    timeout = re.search(r"timeout:\s*(\d+)", block)
    assert timeout is not None
    assert int(timeout.group(1)) >= 900


def _sbom_modules_missing_branch() -> str:
    """The branch that runs when an SBOM module, other than pytest, is absent."""
    tests_meson = (ROOT / "tests" / "meson.build").read_text(encoding="utf-8")
    marker = "elif _sbom_python_modules.returncode() != 0"
    start = tests_meson.index(marker)
    rest = tests_meson[start:]
    return rest[: rest.index("\n    else\n")]


def test_meson_sbom_target_emits_warning_and_visible_skip_when_modules_missing() -> (
    None
):
    branch = _sbom_modules_missing_branch()
    assert "warning(" in branch
    assert "test(\n            'test_build_sbom'" in branch
    tests_meson = (ROOT / "tests" / "meson.build").read_text(encoding="utf-8")
    assert (
        "Python 3 was not found; skipping Python-based meson tests including test_build_sbom"
        in tests_meson
    )
    # No pytest means the test is not registered. The default environment
    # is that interpreter, and registering it would make meson test fail.
    omitted = tests_meson[
        tests_meson.index(
            "\n    else\n",
            tests_meson.index("elif _sbom_python_modules.returncode() != 0"),
        ) :
    ]
    omitted = omitted[: omitted.index("endif")]
    assert "test(" not in omitted
    assert "not registered" in omitted


def _sbom_prerequisite_block() -> tuple[list[str], str]:
    """The modules the Meson lane checks and its fallback test's ``-c`` code."""
    tests_meson = (ROOT / "tests" / "meson.build").read_text(encoding="utf-8")
    modules = re.search(r"_sbom_modules = \[([^\]]*)\]", tests_meson)
    assert modules is not None
    code = re.search(r"'-c',\s*'([^']*)'", _sbom_modules_missing_branch())
    assert code is not None
    return re.findall(r"'([^']+)'", modules.group(1)), code.group(1).replace(
        "\\\\", "\\"
    )


def test_meson_sbom_prerequisites_cover_every_import_and_fail_under_ci() -> None:
    modules, code = _sbom_prerequisite_block()
    assert {
        "jsonschema",
        "nanobind",
        "spdx_tools",
        "license_expression",
    } <= set(modules)
    assert "pytest" not in modules
    tests_meson = (ROOT / "tests" / "meson.build").read_text(encoding="utf-8")
    assert "_sbom_pytest = run_command(" in tests_meson
    environment = {key: value for key, value in os.environ.items() if key != "CI"}
    local = subprocess.run(
        [sys.executable, "-c", code, "missing modules"],
        env=environment,
        capture_output=True,
        text=True,
    )
    assert local.returncode == 77
    assert local.stderr == "missing modules\n"
    ci = subprocess.run(
        [sys.executable, "-c", code, "missing modules"],
        env={**environment, "CI": "true"},
        capture_output=True,
        text=True,
    )
    assert ci.returncode == 1


@pytest.mark.slow
def test_wheel_install_finds_the_embedded_sbom(tmp_path: Path) -> None:
    wheel_dir = tmp_path / "wheel"
    wheel_dir.mkdir()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-build-isolation",
            "--no-deps",
            "--wheel-dir",
            str(wheel_dir),
            str(ROOT),
        ],
        check=True,
    )
    wheel = next(wheel_dir.glob("gpridge-*.whl"))
    site = tmp_path / "site"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--target",
            str(site),
            str(wheel),
        ],
        check=True,
    )
    code = """
import hashlib
import json
import sys
import sysconfig
from pathlib import Path

site_dir = Path(sys.argv[1]).resolve()
for extra in (sysconfig.get_path("purelib"), sysconfig.get_path("platlib")):
    if extra and extra not in sys.path:
        sys.path.append(extra)
sys.path.insert(0, str(site_dir))

import gpridge
from gpridge import _core, build_info

assert Path(gpridge.__file__).resolve().is_relative_to(site_dir), gpridge.__file__
assert Path(_core.__file__).resolve().is_relative_to(site_dir), _core.__file__
assert Path(build_info.__file__).resolve().is_relative_to(site_dir), build_info.__file__

sbom = Path(build_info.__file__).parent / "sbom"
raw = (sbom / "gpridge.cdx.json").read_bytes()
digest = hashlib.sha256(raw).hexdigest()
assert _core.build_info()["sbom_sha256"] == digest
info = build_info.read_build_info()
assert info["source"] == "build-sbom"
assert info["digest_verified"] is True
assert info["sbom_sha256"] == digest
assert isinstance(info["runtime_components"], list)
document = json.loads(raw)
subprojects = {
    prop["value"]
    for component in document["components"]
    for prop in component.get("properties", [])
    if prop["name"] == "gpridge:meson-subproject"
}
# The wheel builds with wrap_mode=forcefallback: these are subprojects.
assert {"eigen", "highway", "rgpot", "anneal"} <= subprojects, subprojects
by_name = {component["name"]: component for component in document["components"]}
assert {"nanobind", "robin-map"} <= by_name.keys(), sorted(by_name)
nb = by_name["nanobind"]
assert nb["version"] == _core._nanobind_version
assert nb["licenses"][0]["expression"] == "BSD-3-Clause"
assert len(nb["hashes"][0]["content"]) == 64
nb_props = {item["name"]: item["value"] for item in nb["properties"]}
assert nb_props["gpridge:header-sha256"] == _core._nanobind_header_sha256
rm = by_name["robin-map"]
assert rm.get("version") not in (None, "unknown", "NOASSERTION")
assert rm["licenses"][0]["expression"] == "MIT"
rm_props = {item["name"]: item["value"] for item in rm["properties"]}
assert len(rm_props["gpridge:header-sha256"]) == 64
for component in document["components"]:
    props = {item["name"]: item["value"] for item in component.get("properties", [])}
    if props.get("gpridge:artifact-origin") == "in-tree":
        assert component["licenses"][0]["expression"] != "NOASSERTION"
assert len(info["dependencies"]) == len(document["components"])
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, str(site)],
        check=True,
        cwd=tmp_path,
    )


def _sbom_environment() -> dict[str, str]:
    return {**os.environ, "SOURCE_DATE_EPOCH": "123456789"}


@pytest.fixture(scope="session")
def sbom_build(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Configure once and build ``gpridge.cdx.json``.

    Every test that requests this fixture is marked slow. The default
    pytest lane and the Meson target both pass ``-m not slow``, so this
    setup stays out of that lane. A full pytest run still builds it, and
    fails without meson and ninja; the test extra installs both.
    """
    if shutil.which("meson") is None or shutil.which("ninja") is None:
        pytest.fail("meson and ninja are required for the SBOM build")
    # A build that touches a wrap must fail the cleanliness check. Preserve
    # the original checkout as evidence and leave user edits alone.
    build = tmp_path_factory.mktemp("sbom-build")
    # Drivers stay at the project default (enabled). IRA is configured only
    # then, and its license has to be a real expression in that build.
    # -j64 is the parallel case: the generator's order-only edge has to
    # pull every in-tree library before it hashes.
    subprocess.run(
        [
            "meson",
            "setup",
            str(build),
            str(ROOT),
            "-Dsbom=enabled",
            "-Dwith_tests=false",
            "-Dwith_python=false",
            "-Dwith_drivers=enabled",
            "-Duse_hdf5=false",
        ],
        check=True,
        env=_sbom_environment(),
    )
    subprocess.run(
        ["ninja", "-C", str(build), "-j", "64", "gpridge.cdx.json"],
        check=True,
        env=_sbom_environment(),
    )
    return build


def test_session_build_fails_without_meson_and_ninja(tmp_path: Path) -> None:
    empty = tmp_path / "bin"
    empty.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            f"{Path(__file__).resolve()}::test_anneal_checkout_stays_clean",
            "-p",
            "no:cacheprovider",
            "-q",
            "-rs",
        ],
        cwd=ROOT,
        env={**os.environ, "PATH": str(empty)},
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode != 0, result.stdout
    assert "meson and ninja are required for the SBOM build" in result.stdout
    assert "skipped" not in result.stdout


def _generate(
    output: Path,
    meson_info: Path,
    *,
    source_root: Path = ROOT,
    environment: dict[str, str] | None = None,
    manifest: Path | None = None,
    extra: tuple[str, ...] = (),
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
            "gpridge",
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
            *(["--in-tree-manifest", str(manifest)] if manifest is not None else []),
            *extra,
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
        manifest=sbom_build / "sbom-in-tree-libraries.json",
    )
    return output


@pytest.mark.slow
def test_documents_are_byte_deterministic(
    sbom_dir: Path, sbom_build: Path, tmp_path: Path
) -> None:
    other = tmp_path / "again"
    _generate(
        other,
        sbom_build / "meson-info",
        environment={**os.environ, "SOURCE_DATE_EPOCH": "123456789"},
        manifest=sbom_build / "sbom-in-tree-libraries.json",
    )
    for name in (
        "gpridge.cdx.json",
        "gpridge.spdx.json",
        "gpridge.spdx3.json",
        "gpridge.sbom.sha256",
        "gpr_sbom_digest.h",
    ):
        assert (sbom_dir / name).read_bytes() == (other / name).read_bytes()


@pytest.mark.slow
def test_primary_digest_is_the_cyclonedx_hash(sbom_dir: Path) -> None:
    digest = hashlib.sha256((sbom_dir / "gpridge.cdx.json").read_bytes()).hexdigest()
    assert (sbom_dir / "gpridge.sbom.sha256").read_text().strip() == digest
    header = (sbom_dir / "gpr_sbom_digest.h").read_text(encoding="utf-8")
    assert f'"{digest}"' in header
    assert '"123456789"' in header


@pytest.mark.slow
def test_cyclonedx_identity_and_artifact_hashes(sbom_dir: Path) -> None:
    document = json.loads((sbom_dir / "gpridge.cdx.json").read_text())
    assert re.fullmatch(
        r"urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-"
        r"[89ab][0-9a-f]{3}-[0-9a-f]{12}",
        document["serialNumber"],
    )
    for component in document["components"]:
        assert component.get("version") not in ("unknown", "NOASSERTION")
        if "version" not in component:
            assert any(
                item["name"] == "gpridge:version-unknown-reason" and item["value"]
                for item in component.get("properties") or []
            )
        _assert_license_known_or_omitted(component)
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


@pytest.mark.slow
def test_build_has_only_available_static_component_metadata(
    sbom_build: Path,
) -> None:
    document = json.loads((sbom_build / "gpridge.cdx.json").read_text())
    components = {item["name"]: item for item in document["components"]}
    expected = {
        "librgsaddle",
        "gpulite",
        "eindir-core",
        "dlpk",
    }
    assert expected <= components.keys()
    ira = components["ira"]
    assert ira["licenses"][0]["expression"] == "GPL-3.0-or-later AND Apache-2.0"
    assert _properties(ira)["gpridge:license-source"] == "spdx-header"
    manifest = json.loads((sbom_build / "sbom-in-tree-libraries.json").read_text())
    entries = {entry["name"]: entry for entry in manifest}
    assert "rgsaddle" not in components
    assert "rgsaddle" not in entries
    _assert_cargo_library(
        sbom_build, components, entries, "librgsaddle", "rgsaddle", sbom_build
    )
    lowered = [name.lower() for name in components]
    assert len(lowered) == len(set(lowered))
    for item in components.values():
        _assert_license_known_or_omitted(item)


@pytest.mark.slow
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
                    "name": "cpp_args",
                    "value": [
                        str(fake_source),
                        str(info.parent),
                        str(Path.home()),
                        "/srv/ann/cache",
                        "banner",
                        "annotation",
                        f"-L{info.parent}",
                        f"-I{fake_source}",
                        f"-Wl,-rpath,{Path.home()}",
                        f"-Wl,-rpath-link,{info.parent}",
                        f"-isystem{fake_source}/include",
                        f"-Wl,-rpath,{info.parent}/lib,-rpath,{fake_source}",
                    ],
                }
            ]
        )
    )
    for name, value in (
        ("intro-dependencies.json", []),
        ("intro-projectinfo.json", {"version": "1", "license": ["MIT"]}),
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
    assert "/srv/" not in rendered
    assert re.search(r"<path-[0-9a-f]{12}>/cache(?![/\w])", rendered)
    assert "banner" in rendered
    assert "annotation" in rendered
    assert "-L/build" in rendered
    assert "-I/source" in rendered
    assert "-Wl,-rpath,/home/<user>" in rendered
    assert "-Wl,-rpath-link,/build" in rendered
    assert "-isystem/source/include" in rendered
    assert "-Wl,-rpath,/build/lib,-rpath,/source" in rendered


@pytest.mark.slow
def test_real_build_sbom_contains_neither_build_dir_nor_home(
    sbom_dir: Path, sbom_build: Path
) -> None:
    rendered = "\n".join(
        (sbom_dir / name).read_text(encoding="utf-8")
        for name in ("gpridge.cdx.json", "gpridge.spdx.json", "gpridge.spdx3.json")
    )
    assert str(sbom_build.resolve()) not in rendered
    assert str(Path.home()) not in rendered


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


def test_scrub_redacts_configure_flag_paths_outside_home_and_the_build_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _generator_module()
    source = tmp_path / "source"
    build = tmp_path / "build"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    scrubbed = module.scrub(
        [
            "-I/opt/vendor/include",
            "-isystem/opt/vendor/include",
            "-L/srv/cache/lib",
            "-Wl,-rpath,/scratch/run/lib",
            "--with-hdf5=/nfs/tools",
            "-DPLUGIN_DIR=/opt/plugins",
            f"-I{source}/include",
            f"-L{build}/sub",
            f"-I{tmp_path}/home/include",
            "-I/usr/include",
        ],
        source,
        build,
    )
    placeholder = "<path-[0-9a-f]{12}>"
    for flag, prefix, name in zip(
        scrubbed[:6],
        ("-I", "-isystem", "-L", "-Wl,-rpath,", "--with-hdf5=", "-DPLUGIN_DIR="),
        ("include", "include", "lib", "lib", "tools", "plugins"),
    ):
        assert re.fullmatch(re.escape(prefix) + placeholder + "/" + name, flag), flag
    assert scrubbed[0][2:] == scrubbed[1][len("-isystem") :]
    assert scrubbed[6:] == [
        "-I/source/include",
        "-L/build/sub",
        "-I/home/<user>/include",
        "-I/usr/include",
    ]


_SCHEMA_DIR = Path(__file__).resolve().parent / "sbom-schemas"
_SCHEMA_FILES = {
    "cyclonedx": "bom-1.5.schema.json",
    "spdx2": "spdx-schema.json",
    "spdx3": "spdx-json-schema.json",
}


def _schema_registry():
    from referencing import Registry, Resource

    resources = []
    for path in sorted(_SCHEMA_DIR.glob("*.json")):
        contents = json.loads(path.read_text(encoding="utf-8"))
        resource = Resource.from_contents(contents)
        resources.append((path.name, resource))
        schema_id = contents.get("$id")
        if isinstance(schema_id, str) and schema_id:
            resources.append((schema_id, resource))
    return Registry().with_resources(resources)


@pytest.fixture(scope="module")
def official_schemas() -> dict[str, dict]:
    missing = [
        name for name in _SCHEMA_FILES.values() if not (_SCHEMA_DIR / name).is_file()
    ]
    assert not missing, missing
    return {
        name: json.loads((_SCHEMA_DIR / filename).read_text(encoding="utf-8"))
        for name, filename in _SCHEMA_FILES.items()
    }


@pytest.mark.parametrize(
    ("document_name", "schema_name"),
    [
        ("gpridge.cdx.json", "cyclonedx"),
        ("gpridge.spdx.json", "spdx2"),
        ("gpridge.spdx3.json", "spdx3"),
    ],
)
@pytest.mark.slow
def test_documents_validate_against_official_json_schemas(
    sbom_dir: Path,
    official_schemas: dict[str, dict],
    document_name: str,
    schema_name: str,
) -> None:
    import jsonschema

    document = json.loads((sbom_dir / document_name).read_text())
    jsonschema.validate(
        document, official_schemas[schema_name], registry=_schema_registry()
    )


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
    sys.modules.pop("gpridge", None)
    sys.modules.pop("gpridge.build_info", None)
    sys.modules.pop("gpridge.component_registry", None)
    return importlib.import_module("gpridge.build_info")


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


def test_without_the_extension_the_sbom_is_read_unverified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = _write_minimal_documents(tmp_path)
    monkeypatch.setenv("GPRIDGE_SBOM_DIR", str(tmp_path))
    try:
        module = _load_build_info()
        monkeypatch.setattr(module, "_core_build_info", lambda: None)
        monkeypatch.setattr(module, "_runtime_components", lambda: None)
        info = module.read_build_info()
    finally:
        sys.path.pop(0)
    assert info["source"] == "build-sbom"
    assert info["sbom_sha256"] == digest
    assert info["digest_verified"] is False
    assert info["runtime_components"] is None


def test_without_the_extension_or_an_sbom_lookup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    try:
        module = _load_build_info()
        monkeypatch.delenv("GPRIDGE_SBOM_DIR", raising=False)
        monkeypatch.setattr(module, "sbom_directories", lambda *_a, **_k: [tmp_path])
        monkeypatch.setattr(module, "_core_build_info", lambda: None)
        monkeypatch.setattr(module, "_runtime_components", lambda: None)
        with pytest.raises(module.SbomLookupError, match="not importable"):
            module.read_build_info()
    finally:
        sys.path.pop(0)


def _write_inventory_documents(directory: Path, names: list[str]) -> str:
    documents = {
        "gpridge.cdx.json": {
            "bomFormat": "CycloneDX",
            "metadata": {"component": {"version": project_version()}},
            "components": [
                {
                    "name": name,
                    "version": "1.0",
                    "purl": f"pkg:generic/{name}@1.0",
                    "licenses": [{"expression": "MIT"}],
                }
                for name in names
            ],
        },
        "gpridge.spdx.json": {"spdxVersion": "SPDX-2.3"},
        "gpridge.spdx3.json": {"@graph": []},
    }
    for name, document in documents.items():
        (directory / name).write_text(json.dumps(document, sort_keys=True))
    return hashlib.sha256((directory / "gpridge.cdx.json").read_bytes()).hexdigest()


def test_build_inventory_is_not_replaced_by_the_runtime_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    digest = _write_inventory_documents(tmp_path, ["openblas", "rgpot", "vesin"])
    runtime = {
        "canonical_json": "{}",
        "sha256": "0" * 64,
        "components": [{"name": "gpridge", "version": "0", "role": "core"}],
    }
    fake = types.ModuleType("gpridge.provenance")
    fake.component_registry = lambda: runtime
    try:
        module = _load_build_info()
        monkeypatch.setitem(sys.modules, "gpridge.provenance", fake)
        monkeypatch.delenv("GPRIDGE_SBOM_DIR", raising=False)
        monkeypatch.setattr(module, "sbom_directories", lambda *_a, **_k: [tmp_path])
        monkeypatch.setattr(
            module,
            "_core_build_info",
            lambda: {"sbom_sha256": digest, "source_date_epoch": "0", "version": "0"},
        )
        info = module.read_build_info()
    finally:
        sys.path.pop(0)
    assert info["source"] == "build-sbom"
    assert set(info["dependencies"]) == {
        "pkg:generic/openblas@1.0",
        "pkg:generic/rgpot@1.0",
        "pkg:generic/vesin@1.0",
    }
    assert info["runtime_components"] == runtime["components"]
    assert info["digest_verified"] is True


def test_disabled_sbom_does_not_search_other_installations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other_install = tmp_path / "other"
    other_install.mkdir()
    _write_inventory_documents(other_install, ["foreign"])
    try:
        module = _load_build_info()
        monkeypatch.setenv("GPRIDGE_SBOM_DIR", str(other_install))
        monkeypatch.setattr(
            module, "sbom_directories", lambda *_a, **_k: [other_install]
        )
        monkeypatch.setattr(
            module,
            "_core_build_info",
            lambda: {"sbom_sha256": "", "source_date_epoch": "", "version": "1.2.3"},
        )
        monkeypatch.setattr(module, "_runtime_components", lambda: [])

        def refuse(*_args, **_kwargs):
            raise AssertionError("a disabled SBOM must not search for documents")

        monkeypatch.setattr(module, "_select_documents", refuse)
        info = module.read_build_info()
    finally:
        sys.path.pop(0)
    assert info["source"] == "sbom-disabled"
    assert info["sbom_sha256"] == ""
    assert info["dependencies"] == {}
    assert info["version"] == "1.2.3"


def _write_info(directory: Path, dependencies: list) -> Path:
    info = directory / "meson-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "intro-dependencies.json").write_text(json.dumps(dependencies))
    (info / "intro-projectinfo.json").write_text(
        json.dumps({"version": "1", "license": ["MIT"]})
    )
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


def _spdx2_edges(document: dict) -> set[tuple[str, str, str]]:
    names = {item["SPDXID"]: item["name"] for item in document["packages"]}
    names.update(
        {item["SPDXID"]: Path(item["fileName"]).name for item in document["files"]}
    )
    names["SPDXRef-DOCUMENT"] = "DOCUMENT"
    return {
        (
            names[item["spdxElementId"]],
            item["relationshipType"],
            names[item["relatedSpdxElement"]],
        )
        for item in document["relationships"]
    }


def _spdx3_edges(document: dict) -> set[tuple[str, str, str]]:
    graph = document["@graph"]
    names = {
        item["spdxId"]: Path(item["name"]).name
        if item["type"] == "software_File"
        else item["name"]
        for item in graph
        if item.get("type") in {"software_Package", "software_File"}
    }
    return {
        (names[item["from"]], item["relationshipType"], names[target])
        for item in graph
        if item.get("relationshipType") in {"contains", "dependsOn"}
        for target in item["to"]
    }


def test_relationships_follow_the_resolved_link_edges(tmp_path: Path) -> None:
    libdir = tmp_path / "lib"
    libdir.mkdir()
    for name in ("gmp", "mpfr", "hdf5", "sz"):
        (libdir / f"lib{name}.so").write_bytes(name.encode())
    output = _generate_case(
        tmp_path,
        [
            {"name": "gmp", "version": "6.3.0", "link_args": [f"-L{libdir}", "-lgmp"]},
            {
                "name": "mpfr",
                "version": "4.2.1",
                "link_args": [f"-L{libdir}", "-lmpfr", "-lgmp"],
            },
            {
                "name": "hdf5",
                "version": "1.14.3",
                "link_args": [f"-L{libdir}", "-lhdf5", "-lsz"],
            },
        ],
    )
    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    assert _spdx2_edges(spdx) == {
        ("DOCUMENT", "DESCRIBES", "gpridge"),
        ("gpridge", "DEPENDS_ON", "gmp"),
        ("gpridge", "DEPENDS_ON", "hdf5"),
        ("gpridge", "DEPENDS_ON", "mpfr"),
        ("gmp", "CONTAINS", "libgmp.so"),
        ("hdf5", "CONTAINS", "libhdf5.so"),
        ("hdf5", "DEPENDS_ON", "libsz.so"),
        ("mpfr", "CONTAINS", "libmpfr.so"),
        ("mpfr", "DEPENDS_ON", "gmp"),
    }
    assert len(spdx["files"]) == len({item["fileName"] for item in spdx["files"]}) == 4
    spdx3 = json.loads((output / "gpridge.spdx3.json").read_text())
    assert _spdx3_edges(spdx3) == {
        (left, kind.lower().replace("depends_on", "dependsOn"), right)
        for left, kind, right in _spdx2_edges(spdx)
        if kind != "DESCRIBES"
    }
    cdx = json.loads((output / "gpridge.cdx.json").read_text())
    (libsz,) = [item for item in cdx["components"] if item["type"] == "file"]
    (libsz_spdx,) = [
        item for item in spdx["files"] if item["fileName"].endswith("/libsz.so")
    ]
    assert libsz == {
        "bom-ref": f"file:{libsz_spdx['fileName']}",
        "type": "file",
        "name": libsz_spdx["fileName"],
        "hashes": [
            {"alg": "SHA-256", "content": hashlib.sha256(b"sz").hexdigest()},
            {"alg": "SHA-1", "content": hashlib.sha1(b"sz").hexdigest()},
        ],
    }
    assert cdx["dependencies"] == [
        {
            "ref": cdx["metadata"]["component"]["bom-ref"],
            "dependsOn": [
                "pkg:generic/gmp@6.3.0",
                "pkg:generic/hdf5@1.14.3",
                "pkg:generic/mpfr@4.2.1",
            ],
        },
        {"ref": "pkg:generic/hdf5@1.14.3", "dependsOn": [libsz["bom-ref"]]},
        {"ref": "pkg:generic/mpfr@4.2.1", "dependsOn": ["pkg:generic/gmp@6.3.0"]},
    ]


def test_spdx_packages_state_files_analyzed_and_a_verification_code(
    tmp_path: Path,
) -> None:
    libdir = tmp_path / "lib"
    libdir.mkdir()
    blobs = {"libmpfr.so": b"mpfr", "libgmp.so": b"gmp"}
    for name, blob in blobs.items():
        (libdir / name).write_bytes(blob)
    output = _generate_case(
        tmp_path,
        [
            {
                "name": "mpfr",
                "version": "4.2.1",
                "link_args": [f"-L{libdir}", "-lmpfr", "-lgmp"],
            },
            {"name": "eigen", "version": "3.4.0", "link_args": []},
        ],
    )
    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    packages = {item["name"]: item for item in spdx["packages"]}
    assert {name: item["filesAnalyzed"] for name, item in packages.items()} == {
        "gpridge": False,
        "mpfr": True,
        "eigen": False,
    }
    expected = hashlib.sha1(
        hashlib.sha1(blobs["libmpfr.so"]).hexdigest().encode()
    ).hexdigest()
    assert packages["mpfr"]["packageVerificationCode"] == {
        "packageVerificationCodeValue": expected
    }
    assert "packageVerificationCode" not in packages["eigen"]
    assert "packageVerificationCode" not in packages["gpridge"]
    for item in spdx["files"]:
        blob = blobs[Path(item["fileName"]).name]
        assert {
            (checksum["algorithm"], checksum["checksumValue"])
            for checksum in item["checksums"]
        } == {
            ("SHA1", hashlib.sha1(blob).hexdigest()),
            ("SHA256", hashlib.sha256(blob).hexdigest()),
        }
    contains = {
        item["spdxElementId"]
        for item in spdx["relationships"]
        if item["relationshipType"] == "CONTAINS"
    }
    assert contains == {
        item["SPDXID"] for item in spdx["packages"] if item["filesAnalyzed"]
    }


def _spdx_validation_messages(path: Path) -> list[str]:
    from spdx_tools.spdx.parser.parse_anything import parse_file
    from spdx_tools.spdx.validation.document_validator import (
        validate_full_spdx_document,
    )

    return [
        item.validation_message
        for item in validate_full_spdx_document(parse_file(str(path)), "SPDX-2.3")
    ]


def test_spdx_document_passes_the_spdx_tools_validator(tmp_path: Path) -> None:
    libdir = tmp_path / "lib"
    libdir.mkdir()
    for name in ("gmp", "mpfr", "sz", "hdf5"):
        (libdir / f"lib{name}.so").write_bytes(name.encode())
    output = _generate_case(
        tmp_path,
        [
            {"name": "gmp", "version": "6.3.0", "link_args": [f"-L{libdir}", "-lgmp"]},
            {
                "name": "mpfr",
                "version": "4.2.1",
                "link_args": [f"-L{libdir}", "-lmpfr", "-lgmp"],
            },
            {
                "name": "hdf5",
                "version": "1.14.3",
                "link_args": [f"-L{libdir}", "-lhdf5", "-lsz"],
            },
            {"name": "openblas", "version": "0.3.26", "link_args": []},
            {"name": "dl", "type": "builtin", "version": "unknown", "link_args": []},
        ],
    )
    assert _spdx_validation_messages(output / "gpridge.spdx.json") == []


# SPDX 2.3 clauses 6 to 8: (clause, JSON field, cardinality in 2.3, in 2.2).
# 2.3 relaxed the license and copyright fields to optional, an absent field
# reading as NOASSERTION; 2.2 required them. spdx-tools checks neither, so
# the field list is checked here, and every field either version requires
# has to be written.
_SPDX23_FIELDS = {
    "document": (
        ("6.1", "spdxVersion", "1..1", "1..1"),
        ("6.2", "dataLicense", "1..1", "1..1"),
        ("6.3", "SPDXID", "1..1", "1..1"),
        ("6.4", "name", "1..1", "1..1"),
        ("6.5", "documentNamespace", "1..1", "1..1"),
        ("6.8", "creationInfo.creators", "1..*", "1..*"),
        ("6.9", "creationInfo.created", "1..1", "1..1"),
    ),
    "package": (
        ("7.1", "name", "1..1", "1..1"),
        ("7.2", "SPDXID", "1..1", "1..1"),
        ("7.7", "downloadLocation", "1..1", "1..1"),
        ("7.13", "licenseConcluded", "0..1", "1..1"),
        ("7.15", "licenseDeclared", "0..1", "1..1"),
        ("7.17", "copyrightText", "0..1", "1..1"),
    ),
    # Required only when filesAnalyzed is true.
    "analyzed-package": (
        ("7.9", "packageVerificationCode", "0..1", "0..1"),
        ("7.14", "licenseInfoFromFiles", "0..*", "1..*"),
    ),
    "file": (
        ("8.1", "fileName", "1..1", "1..1"),
        ("8.2", "SPDXID", "1..1", "1..1"),
        ("8.4", "checksums", "1..*", "1..*"),
        ("8.5", "licenseConcluded", "0..1", "1..1"),
        ("8.6", "licenseInfoInFiles", "0..*", "1..*"),
        ("8.8", "copyrightText", "0..1", "1..1"),
    ),
}
_SPDX_LICENSE_FIELDS = frozenset(
    {
        "licenseConcluded",
        "licenseDeclared",
        "licenseInfoFromFiles",
        "licenseInfoInFiles",
    }
)


def _spdx23_field(element: dict, dotted: str):
    value = element
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _spdx23_missing_fields(document: dict) -> list[str]:
    """Each ``kind clause field`` a required SPDX 2.3 or 2.2 field lacks."""
    from license_expression import get_spdx_licensing

    licensing = get_spdx_licensing()
    elements = [("document", document)]
    for package in document.get("packages") or []:
        elements.append(("package", package))
        if package.get("filesAnalyzed", True):
            elements.append(("analyzed-package", package))
    elements.extend(("file", item) for item in document.get("files") or [])
    missing = []
    for kind, element in elements:
        label = element.get("SPDXID", kind)
        for clause, field, *cardinalities in _SPDX23_FIELDS[kind]:
            required = kind == "analyzed-package" or any(
                item.startswith("1") for item in cardinalities
            )
            if not required:
                continue
            value = _spdx23_field(element, field)
            if value is None or value == "" or value == []:
                missing.append(f"{label} {clause} {field}")
                continue
            if field in _SPDX_LICENSE_FIELDS:
                for expression in value if isinstance(value, list) else [value]:
                    if expression not in {"NOASSERTION", "NONE"}:
                        licensing.parse(expression, validate=True, strict=True)
            if field == "copyrightText" and not isinstance(value, str):
                missing.append(f"{label} {clause} {field} is not text")
    return missing


def test_spdx_elements_carry_every_field_the_specification_requires(
    tmp_path: Path,
) -> None:
    libdir = tmp_path / "lib"
    libdir.mkdir()
    for name in ("mpfr", "gmp", "sz", "hdf5"):
        (libdir / f"lib{name}.so").write_bytes(name.encode())
    output = _generate_case(
        tmp_path,
        [
            {
                "name": "mpfr",
                "version": "4.2.1",
                "link_args": [f"-L{libdir}", "-lmpfr", "-lgmp"],
            },
            {
                "name": "hdf5",
                "version": "1.14.3",
                "link_args": [f"-L{libdir}", "-lhdf5", "-lsz"],
            },
            {"name": "eigen", "version": "3.4.0", "link_args": []},
        ],
    )
    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    assert spdx["files"]
    assert any(item["filesAnalyzed"] for item in spdx["packages"])
    assert _spdx23_missing_fields(spdx) == []
    for item in spdx["files"]:
        assert item["licenseConcluded"] == "NOASSERTION"
        assert item["licenseInfoInFiles"] == ["NOASSERTION"]
        assert item["copyrightText"] == "NOASSERTION"
    assert {item["copyrightText"] for item in spdx["packages"]} == {"NOASSERTION"}


def test_root_copyright_comes_from_the_project_license_file(tmp_path: Path) -> None:
    source = _fake_source(tmp_path)
    (source / "LICENSE").write_text(
        "MIT License\n\nCopyright (c) gpridge developers of the fixture\n\n"
        "Permission is hereby\n"
    )
    info = _write_info(tmp_path / "build", [])
    output = tmp_path / "out"
    _generate(
        output,
        info,
        source_root=source,
        environment={**os.environ, "SOURCE_DATE_EPOCH": "0"},
    )
    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    (root,) = spdx["packages"]
    assert root["copyrightText"] == "Copyright (c) gpridge developers of the fixture"


def test_crates_and_vendored_code_hang_off_their_owning_component() -> None:
    module = _generator_module()
    artifact = {
        "path": "/build/libanneal.a",
        "relative": "build/libanneal.a",
        "sha256": "0" * 64,
        "sha1": "0" * 40,
    }

    def component(name: str, **extra) -> dict:
        return {
            "name": name,
            "version": "1",
            "purl": f"pkg:generic/{name}@1",
            "license": "MIT",
            "license_source": "cargo-manifest",
            "files": [],
            **extra,
        }

    components = [
        component("anneal-core", files=[artifact], sha256=artifact["sha256"]),
        component("nanobind"),
        component("rgsaddle", parent="anneal-core"),
        component("robin-map", parent="nanobind"),
    ]
    top, edges = module.dependency_graph(components)
    assert top == ["anneal-core", "nanobind"]
    assert edges["anneal-core"]["packages"] == ["rgsaddle"]
    assert edges["nanobind"]["packages"] == ["robin-map"]
    document = module.spdx2_document(
        "gpridge",
        "1",
        "MIT",
        components,
        "1970-01-01T00:00:00Z",
        "x",
        "0" * 64,
        "tracked-tree",
        copyright_text="NOASSERTION",
        provenance="",
    )
    assert _spdx2_edges(document) == {
        ("DOCUMENT", "DESCRIBES", "gpridge"),
        ("gpridge", "DEPENDS_ON", "anneal-core"),
        ("gpridge", "DEPENDS_ON", "nanobind"),
        ("anneal-core", "CONTAINS", "libanneal.a"),
        ("anneal-core", "DEPENDS_ON", "rgsaddle"),
        ("nanobind", "DEPENDS_ON", "robin-map"),
    }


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


_INVALID_LICENSE_EXPRESSIONS = (
    "MIT AND",
    "(MIT OR Apache-2.0",
    "MIT Apache-2.0",
    "MIT/Apache-2.0",
    "BSD",
    "Foo-1.0",
    "LicenseRef-unregistered",
    "Classpath-exception-2.0",
    "GPL-2.0-or-later WITH MIT",
    "GPL",
    "GPL-2.0+",
    "LicenseRef-scancode-3com-microcode",
)


@pytest.mark.parametrize("expression", _INVALID_LICENSE_EXPRESSIONS)
def test_an_invalid_license_expression_is_rejected(expression: str) -> None:
    module = _generator_module()
    with pytest.raises(module.InvalidLicenseExpression, match="dependency fixture"):
        module.dependency_license_source({"name": "fixture", "license": expression})
    with pytest.raises(module.InvalidLicenseExpression):
        module.known_license(expression)


@pytest.mark.parametrize(
    "expression",
    [
        "MIT",
        "(MIT OR Apache-2.0) AND BSD-3-Clause",
        "GPL-3.0-or-later AND Apache-2.0",
        "GPL-2.0-or-later WITH Classpath-exception-2.0",
    ],
)
def test_a_valid_license_expression_is_kept_as_written(expression: str) -> None:
    module = _generator_module()
    assert module.dependency_license_source(
        {"name": "fixture", "license": expression}
    ) == (expression, "dependency-metadata")
    assert module.known_license(expression)
    assert not module.known_license("NOASSERTION")


def test_every_curated_license_is_an_spdx_expression() -> None:
    module = _generator_module()
    for name, expression in module._KNOWN_LICENSES.items():
        assert module.known_license(expression), name
    for expression in module._LEGACY_LICENSE_NAMES.values():
        assert module.known_license(expression)


def test_generation_stops_on_an_invalid_license(tmp_path: Path) -> None:
    source = _fake_source(tmp_path)
    info = _write_info(
        tmp_path / "build",
        [{"name": "fixture", "version": "1.0", "license": "GPL", "link_args": []}],
    )
    command = [
        sys.executable,
        str(GENERATOR),
        "--source-root",
        str(source),
        "--meson-info",
        str(info),
        "--name",
        "gpridge",
        "--version",
        "1",
        *(
            item
            for flag, name in (
                ("--cdx", "gpridge.cdx.json"),
                ("--spdx", "gpridge.spdx.json"),
                ("--spdx3", "gpridge.spdx3.json"),
                ("--sha", "gpridge.sbom.sha256"),
                ("--header", "gpr_sbom_digest.h"),
            )
            for item in (flag, str(tmp_path / "out" / name))
        ),
    ]
    environment = {**os.environ, "SOURCE_DATE_EPOCH": "0"}
    failed = subprocess.run(command, capture_output=True, text=True, env=environment)
    assert failed.returncode != 0
    assert "dependency fixture" in failed.stderr
    assert "'GPL'" in failed.stderr
    assert not (tmp_path / "out" / "gpridge.cdx.json").exists()
    info_ok = _write_info(tmp_path / "build-ok", [])
    root = subprocess.run(
        [*command[:5], str(info_ok), *command[6:], "--license", "MIT-ish"],
        capture_output=True,
        text=True,
        env=environment,
    )
    assert root.returncode != 0
    assert "--license" in root.stderr
    assert "'MIT-ish'" in root.stderr


def _generate_root_license(
    tmp_path: Path, license: list[str] | None
) -> subprocess.CompletedProcess[str]:
    info = _write_info(tmp_path / "build", [])
    project: dict = {"version": "1"}
    if license is not None:
        project["license"] = license
    (info / "intro-projectinfo.json").write_text(json.dumps(project))
    output = tmp_path / "out"
    output.mkdir()
    return subprocess.run(
        [
            sys.executable,
            str(GENERATOR),
            "--source-root",
            str(_fake_source(tmp_path)),
            "--meson-info",
            str(info),
            "--name",
            "fixture",
            "--version",
            "1",
            *(
                item
                for flag, name in (
                    ("--cdx", "gpridge.cdx.json"),
                    ("--spdx", "gpridge.spdx.json"),
                    ("--spdx3", "gpridge.spdx3.json"),
                    ("--sha", "gpridge.sbom.sha256"),
                    ("--header", "gpr_sbom_digest.h"),
                )
                for item in (flag, str(output / name))
            ),
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "SOURCE_DATE_EPOCH": "0"},
    )


def test_root_license_is_the_project_license_meson_records(tmp_path: Path) -> None:
    generated = _generate_root_license(tmp_path, ["MIT OR Apache-2.0", "BSD-3-Clause"])
    assert generated.returncode == 0, generated.stderr
    cdx = json.loads((tmp_path / "out" / "gpridge.cdx.json").read_text())
    assert cdx["metadata"]["component"]["licenses"] == [
        {"expression": "(MIT OR Apache-2.0) AND BSD-3-Clause"}
    ]
    for path, flag in (
        (ROOT / "meson.build", "'--license'"),
        (ROOT / "scripts" / "dist_sbom.py", '"--license"'),
    ):
        assert flag not in path.read_text(encoding="utf-8"), path


def test_a_project_without_a_license_needs_one_on_the_command_line(
    tmp_path: Path,
) -> None:
    generated = _generate_root_license(tmp_path, None)
    assert generated.returncode != 0
    assert "no root license" in generated.stderr
    assert not (tmp_path / "out" / "gpridge.cdx.json").exists()


def test_unknown_license_is_not_fabricated_as_mit() -> None:
    module = _generator_module()
    assert module.dependency_license({"name": "unmapped"}) == "NOASSERTION"
    assert (
        module.dependency_license({"name": "eIgEn3", "version": "3.4.0"}) == "MPL-2.0"
    )


def test_cargo_child_crates_follow_their_parent_archive(tmp_path: Path) -> None:
    module = _generator_module()
    source = _fake_source(tmp_path)
    anneal = source / "subprojects" / "anneal"
    anneal.mkdir(parents=True)
    (anneal / "Cargo.lock").write_text(
        'version = 3\n\n[[package]]\nname = "rgsaddle"\nversion = "0.3.2"\n'
    )
    metadata = module.SubprojectMetadata(source, {"version": "1", "subprojects": []})
    parent = [{"name": "anneal-core", "subproject": "anneal"}]
    components = {
        item["name"]: item for item in module.static_components(metadata, parent)
    }
    assert set(components) == {"rgsaddle"}
    assert components["rgsaddle"]["version"] == "0.3.2"
    assert components["rgsaddle"]["license"] == "MIT"
    assert components["rgsaddle"]["license_source"] == "curated"
    assert components["rgsaddle"]["subproject"] == "anneal"
    assert components["rgsaddle"]["parent"] == "anneal-core"
    assert module.static_components(metadata, []) == []


def test_lockfile_alone_cannot_enable_an_optional_crate(tmp_path: Path) -> None:
    module = _generator_module()
    source = _fake_source(tmp_path)
    anneal = source / "subprojects" / "anneal"
    anneal.mkdir(parents=True)
    (anneal / "Cargo.lock").write_text(
        'version = 3\n\n[[package]]\nname = "rgsaddle"\nversion = "3.1.0"\n'
    )
    (anneal / "Cargo.toml").write_text(
        '[dependencies]\nrgsaddle = { version = "3.1", optional = true }\n'
    )
    metadata = module.SubprojectMetadata(source, {"version": "1", "subprojects": []})
    parent = [{"name": "anneal-core", "subproject": "anneal"}]
    assert module.static_components(metadata, parent) == []


def _subproject_fixture(tmp_path: Path) -> tuple[Path, dict]:
    """A source tree with subprojects that declare metadata in each format."""
    source = _fake_source(tmp_path)
    subprojects = source / "subprojects"
    subprojects.mkdir()
    # Wrap directory with a version suffix and a pre-SPDX Meson license.
    (subprojects / "eigen.wrap").write_text(
        "[wrap-file]\ndirectory = eigen-3.4.0\nsource_url = https://example\n"
    )
    eigen = subprojects / "eigen-3.4.0"
    eigen.mkdir()
    (eigen / "meson.build").write_text(
        "project(\n  'eigen',\n  'cpp',\n  # version: '0.0.1'\n"
        "  meson_version : '>=0.56',\n  license : 'MPL2',\n"
        "  version : '3.4.0',\n)\n"
    )
    # Meson project version comes from introspection; the license from the
    # Cargo workspace because project() declares none.
    rgpot = subprojects / "rgpot"
    (rgpot / "third_party" / "vesin").mkdir(parents=True)
    (rgpot / "meson.build").write_text(
        "project('rgpot', 'cpp', version: f'@0@'.format(x))\n"
    )
    (rgpot / "Cargo.toml").write_text(
        '[workspace]\nmembers = ["core"]\n[workspace.package]\nlicense = "MIT"\n'
    )
    (rgpot / "third_party" / "vesin" / "vesin-single-build.cpp").write_text(
        "// automatically generated\n// vesin version: 0.6.0\n"
    )
    # A crate whose manifest license differs from the curated table.
    (subprojects / "anneal.wrap").write_text(
        "[wrap-git]\nurl = https://example/anneal.git\nrevision = abc123\n"
    )
    anneal = subprojects / "anneal"
    anneal.mkdir()
    (anneal / "Cargo.toml").write_text(
        '[package]\nname = "anneal-core"\nversion = "0.12.0"\n'
        'license = "Apache-2.0 OR MIT"\n'
    )
    (anneal / "Cargo.lock").write_text(
        'version = 3\n[[package]]\nname = "anneal-core"\nversion = "0.12.0"\n'
    )
    (anneal / "meson.build").write_text(
        "project('anneal', 'c', version: '0.5.0', license: 'MIT')\n"
    )
    # Git wrap without a project version: the wrap revision is the version.
    (subprojects / "core-math.wrap").write_text(
        "[wrap-git]\nurl = https://example/core-math.git\n"
        "revision = 660067dfd3e751c8f07acc31c899ff410aa7206e\n"
        "patch_directory = core-math\n"
    )
    core_math = subprojects / "core-math"
    core_math.mkdir()
    (core_math / "meson.build").write_text(
        "project('gpr_core_math', 'c', license: 'MIT')\n"
    )
    # Only a license file.
    gpulite = subprojects / "gpulite"
    gpulite.mkdir()
    (gpulite / "meson.build").write_text(
        "project('gpulite', 'cpp', version: '1.1.1')\n"
    )
    (gpulite / "LICENSE").write_text("MIT License\n\nPermission is hereby granted\n")
    # Nothing declares a license.
    bare = subprojects / "bare"
    bare.mkdir()
    (bare / "meson.build").write_text("project('bare', 'c', version: '2.0')\n")
    project = {
        "version": "1.2.3",
        "license": ["MIT"],
        "subproject_dir": "subprojects",
        "subprojects": [
            {"name": "eigen", "version": "3.4.0", "descriptive_name": "eigen"},
            {"name": "rgpot", "version": "3.7.0", "descriptive_name": "rgpot"},
            {"name": "anneal", "version": "0.5.0", "descriptive_name": "anneal-core"},
            {"name": "core-math", "version": "undefined", "descriptive_name": "x"},
            {"name": "gpulite", "version": "1.1.1", "descriptive_name": "gpulite"},
            {"name": "bare", "version": "2.0", "descriptive_name": "bare"},
        ],
    }
    return source, project


def test_meson_project_keywords_read_only_the_project_call() -> None:
    module = _generator_module()
    keywords = module.meson_project_keywords(
        "# project('decoy', version: '9')\n"
        "project(\n  'eigen', 'cpp',\n  meson_version : '>=0.56',\n"
        "  license : ['MIT', 'Apache-2.0'],\n  version : '3.4.0',\n"
        "  default_options : ['cpp_std=c++14'],\n)\n"
        "x = dependency('y', version: '>=1')\n"
    )
    assert keywords["version"] == "3.4.0"
    assert keywords["meson_version"] == ">=0.56"
    assert keywords["license"] == ["MIT", "Apache-2.0"]
    assert "version" not in module.meson_project_keywords(
        "project('rgpot', 'cpp', version: f'@0@'.format(v))\n"
    )


def test_in_tree_versions_and_licenses_come_from_subproject_metadata(
    tmp_path: Path,
) -> None:
    module = _generator_module()
    source, project = _subproject_fixture(tmp_path)
    build = tmp_path / "build"
    build.mkdir()
    entries = []
    for name, subproject, crate in (
        ("vesin", "rgpot", ""),
        ("rgpot", "rgpot", ""),
        ("anneal-core", "anneal", "anneal-core"),
        ("core-math", "core-math", ""),
        ("gpr_canonical_tiles", "", ""),
    ):
        library = build / f"lib{name}.a"
        library.write_bytes(name.encode())
        entries.append(
            {
                "name": name,
                "subproject": subproject,
                "crate": crate,
                "path": str(library),
            }
        )
    metadata = module.SubprojectMetadata(source, project)
    components = {
        item["name"]: item
        for item in module.components_from_manifest(entries, source, build, metadata)
    }
    assert components["vesin"]["version"] == "0.6.0"
    assert components["vesin"]["version_source"] == "vendored-source"
    assert components["vesin"]["license"] == "BSD-3-Clause"
    assert components["rgpot"]["version"] == "3.7.0"
    assert components["rgpot"]["license"] == "MIT"
    assert components["rgpot"]["license_source"] == "cargo-manifest"
    assert components["anneal-core"]["version"] == "0.12.0"
    assert components["anneal-core"]["version_source"] == "cargo-lock"
    assert components["anneal-core"]["license"] == "Apache-2.0 OR MIT"
    assert components["core-math"]["version"] == (
        "660067dfd3e751c8f07acc31c899ff410aa7206e"
    )
    assert components["core-math"]["version_source"] == "wrap-revision"
    assert components["core-math"]["license"] == "MIT"
    assert components["gpr_canonical_tiles"]["version"] == "1.2.3"
    assert components["gpr_canonical_tiles"]["license"] == "MIT"
    for item in components.values():
        assert item["license"] != "NOASSERTION", item["name"]


def test_vendored_version_without_a_marker_is_unknown_with_a_reason(
    tmp_path: Path,
) -> None:
    module = _generator_module()
    source, project = _subproject_fixture(tmp_path)
    marker = source / "subprojects/rgpot/third_party/vesin/vesin-single-build.cpp"
    marker.write_text("// automatically generated\n")
    library = tmp_path / "libvesin.a"
    library.write_bytes(b"vesin")
    metadata = module.SubprojectMetadata(source, project)
    (component,) = module.components_from_manifest(
        [{"name": "vesin", "subproject": "rgpot", "crate": "", "path": str(library)}],
        source,
        tmp_path,
        metadata,
    )
    assert component["version"] == "NOASSERTION"
    assert "version marker" in component["version_reason"]
    assert component["purl"] == "pkg:generic/vesin"
    rendered = module._cyclonedx_component(component)
    assert {
        "name": "gpridge:version-unknown-reason",
        "value": component["version_reason"],
    } in rendered["properties"]


def test_every_configured_subproject_is_a_component(tmp_path: Path) -> None:
    module = _generator_module()
    source, project = _subproject_fixture(tmp_path)
    metadata = module.SubprojectMetadata(source, project)
    existing = [{"name": "rgpot", "subproject": "rgpot"}]
    targets = [
        {"subproject": "bare", "type": "static library"},
        {"subproject": "gpulite", "type": "executable"},
    ]
    components = {
        item["name"]: item
        for item in module.subproject_components(metadata, existing, targets)
    }
    assert set(components) == {"eigen", "anneal", "core-math", "gpulite", "bare"}
    assert components["eigen"]["version"] == "3.4.0"
    assert components["eigen"]["license"] == "MPL-2.0"
    assert components["eigen"]["header_only"] is True
    assert components["gpulite"]["license"] == "MIT"
    assert components["gpulite"]["license_source"] == "license-file"
    assert components["bare"]["license"] == "NOASSERTION"
    assert components["bare"]["header_only"] is False
    assert components["core-math"]["version_source"] == "wrap-revision"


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


@pytest.mark.slow
def test_root_digest_covers_the_tracked_tree(sbom_dir: Path) -> None:
    document = json.loads((sbom_dir / "gpridge.cdx.json").read_text())
    root_hash = _component_properties(document)["gpridge:source-tree-sha256"]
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
        assert props["gpridge:source-digest-scope"] == "source-tree"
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
        props["hash"] = props["gpridge:source-tree-sha256"]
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


def test_source_tree_digest_is_an_annotation_not_a_package_checksum(
    tmp_path: Path,
) -> None:
    module = _generator_module()
    output = _generate_case(tmp_path, [])
    digest, scope = module.source_digest(tmp_path / "source")
    assert scope == "source-tree"
    cdx = json.loads((output / "gpridge.cdx.json").read_text())
    root = cdx["metadata"]["component"]
    assert "hashes" not in root
    assert _component_properties(cdx)["gpridge:source-tree-sha256"] == digest
    statement = module.source_tree_statement(digest, scope)
    assert digest in statement and "not the checksum" in statement
    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    (package,) = [item for item in spdx["packages"] if item["name"] == "gpridge"]
    assert "checksums" not in package
    annotation, provenance = package["annotations"]
    assert annotation["annotationType"] == "OTHER"
    assert annotation["annotator"] == "Tool: gpridge-sbom"
    assert annotation["comment"] == statement
    assert provenance["comment"].startswith("gpridge build provenance: ")
    graph = json.loads((output / "gpridge.spdx3.json").read_text())["@graph"]
    (root3,) = [
        item
        for item in graph
        if item.get("type") == "software_Package" and item["name"] == "gpridge"
    ]
    assert "verifiedUsing" not in root3
    (note,) = [
        item
        for item in graph
        if item.get("type") == "Annotation"
        and item["spdxId"].endswith("#source-tree-digest")
    ]
    assert note["subject"] == root3["spdxId"]
    assert note["annotationType"] == "other"
    assert note["statement"] == statement
    rendered = "".join(
        (output / name).read_text()
        for name in ("gpridge.spdx.json", "gpridge.spdx3.json")
    )
    assert rendered.count(digest) == 2


def _tracked_tree(directory: Path, entries: dict[str, tuple[str, bytes]]) -> Path:
    """A git work tree whose index holds ``{path: (kind, bytes)}``.

    ``kind`` is ``file``, ``exec`` or ``link``; a link's bytes are its target.
    """
    directory.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=directory, check=True)
    for rel, (kind, content) in entries.items():
        path = directory / rel
        if kind == "link":
            os.symlink(os.fsdecode(content), path)
            continue
        path.write_bytes(content)
        path.chmod(0o755 if kind == "exec" else 0o644)
    subprocess.run(["git", "add", "-A"], cwd=directory, check=True)
    return directory


def test_source_digest_separates_file_kind_mode_and_entry_boundaries(
    tmp_path: Path,
) -> None:
    module = _generator_module()
    cases = {
        "file": {"a": ("file", b"b")},
        "symlink": {"a": ("link", b"b")},
        "executable": {"a": ("exec", b"b")},
        "one-file": {"a": ("file", b"X\0\0\0\0\0\0\0\x01b\0\0\0\0\0\0\0\x01Y")},
        "two-files": {"a": ("file", b"X"), "b": ("file", b"Y")},
        "nul-split": {"a": ("file", b"X\0b\0Y")},
    }
    digests = {}
    for name, entries in cases.items():
        digest, scope = module.source_digest(_tracked_tree(tmp_path / name, entries))
        assert scope == "tracked-tree"
        digests[name] = digest
    assert len(set(digests.values())) == len(digests), digests
    again, _ = module.source_digest(
        _tracked_tree(tmp_path / "file-again", cases["file"])
    )
    assert again == digests["file"]


def _committed_repo(directory: Path, files: dict[str, str]) -> Path:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Rohit Goswami",
        "GIT_AUTHOR_EMAIL": "rgoswami@ieee.org",
        "GIT_COMMITTER_NAME": "Rohit Goswami",
        "GIT_COMMITTER_EMAIL": "rgoswami@ieee.org",
    }
    directory.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=directory, check=True, env=env)
    for rel, text in files.items():
        (directory / rel).parent.mkdir(parents=True, exist_ok=True)
        (directory / rel).write_text(text)
    subprocess.run(["git", "add", "-A"], cwd=directory, check=True, env=env)
    subprocess.run(
        ["git", "commit", "-q", "-m", "init"], cwd=directory, check=True, env=env
    )
    return directory


def test_untracked_and_ignored_build_inputs_make_the_tree_dirty(
    tmp_path: Path,
) -> None:
    module = _generator_module()
    source = _committed_repo(
        tmp_path / "repo",
        {
            "meson.build": "project('t')\n",
            ".gitignore": "fallback/\n*.log\n",
            "src.cpp": "int x;\n",
        },
    )
    clean, scope = module.source_digest(source)
    assert scope == "tracked-tree"
    assert module.git_provenance(source, "v")[1] == "false"
    (source / "notes.log").write_text("not read by the build\n")
    (source / "README.local").write_text("not read by the build\n")
    build = source / "builddir"
    (build / "meson-private").mkdir(parents=True)
    (build / "generated.h").write_text("#define OUTPUT 1\n")
    venv = source / ".venv"
    venv.mkdir()
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    (venv / "module.py").write_text("x = 1\n")
    checkout = source / "subprojects" / "dep"
    (checkout / "subprojects").mkdir(parents=True)
    (checkout / "dep.h").write_text("#define DEP 1\n")
    (checkout / "subprojects" / "inner.wrap").write_text("[wrap-file]\n")
    (source / "subprojects" / "inner.wrap").write_text("[wrap-file]\n")
    assert module.untracked_build_inputs(source) == []
    assert module.source_digest(source) == (clean, "tracked-tree")
    assert module.git_provenance(source, "v")[1] == "false"
    for rel in ("fallback/config.h", "extra.h", "subprojects/other.wrap"):
        path = source / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#define FALLBACK 1\n")
        assert module.untracked_build_inputs(source) == [rel]
        assert module.git_provenance(source, "v")[1] == "true", rel
        first, _scope = module.source_digest(source)
        assert first != clean, rel
        path.write_text("#define FALLBACK 2\n")
        assert module.source_digest(source)[0] not in {clean, first}, rel
        assert source / rel in module.tracked_source_files(source)
        path.unlink()
    assert module.source_digest(source) == (clean, "tracked-tree")


def test_a_tree_without_git_hashes_every_source_file(tmp_path: Path) -> None:
    module = _generator_module()
    source = _fake_source(tmp_path)
    (source / "src.cpp").write_text("int x;\n")
    first, scope = module.source_digest(source)
    assert scope == "source-tree"
    assert first != hashlib.sha256((source / "meson.build").read_bytes()).hexdigest()
    (source / "src.cpp").write_text("int y;\n")
    second = module.source_digest(source)[0]
    assert second != first
    (source / "data.txt").write_text("read by a custom target\n")
    third = module.source_digest(source)[0]
    assert third not in {first, second}
    build = source / "build"
    (build / "meson-private").mkdir(parents=True)
    (build / "output.o").write_bytes(b"\0")
    assert module.source_digest(source)[0] == third
    assert set(module.tracked_source_files(source)) == {
        source / "meson.build",
        source / "src.cpp",
        source / "data.txt",
    }


def test_git_inspection_failures_stop_generation(tmp_path: Path) -> None:
    module = _generator_module()
    source = _committed_repo(tmp_path / "repo", {"meson.build": "project('t')\n"})
    real_git = shutil.which("git")
    assert real_git is not None
    shims = tmp_path / "shims"
    shims.mkdir()
    (shims / "git").write_text(
        "#!/bin/sh\n"
        'case " $* " in *" status "*) echo "status is broken" >&2; exit 128;; esac\n'
        f"exec '{real_git}' \"$@\"\n"
    )
    (shims / "git").chmod(0o755)
    broken = {**os.environ, "PATH": f"{shims}{os.pathsep}{os.environ['PATH']}"}
    info = _write_info(tmp_path / "build", [])
    with pytest.raises(subprocess.CalledProcessError):
        _generate(
            tmp_path / "status",
            info,
            source_root=source,
            environment={**broken, "SOURCE_DATE_EPOCH": "0"},
        )
    unreadable = tmp_path / "unreadable"
    unreadable.mkdir()
    (unreadable / "meson.build").write_text("project('t')\n")
    (unreadable / ".git").write_text("gitdir: /nonexistent/gitdir\n")
    with pytest.raises(subprocess.CalledProcessError):
        _generate(
            tmp_path / "unreadable-out",
            info,
            source_root=unreadable,
            environment={**os.environ, "SOURCE_DATE_EPOCH": "0"},
        )
    with pytest.raises(module.GitInspectionError):
        module.git_provenance(unreadable, "v")
    with pytest.raises(module.GitInspectionError):
        module.source_digest(unreadable)


def test_a_repository_without_a_commit_is_dirty(tmp_path: Path) -> None:
    module = _generator_module()
    source = _tracked_tree(tmp_path / "unborn", {"meson.build": ("file", b"x\n")})
    assert module.git_provenance(source, "v") == ("v", "true")


def test_depfile_lists_the_git_head_and_its_branch_ref(tmp_path: Path) -> None:
    module = _generator_module()
    source = _committed_repo(tmp_path / "repo", {"meson.build": "project('t')\n"})
    branch = subprocess.run(
        ["git", "-C", str(source), "symbolic-ref", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    info = _write_info(tmp_path / "build", [])
    depfile = tmp_path / "gpridge-sbom.d"
    _generate(
        tmp_path / "out",
        info,
        source_root=source,
        environment={**os.environ, "SOURCE_DATE_EPOCH": "0"},
        extra=("--depfile", str(depfile)),
    )
    listed = depfile.read_text(encoding="utf-8").split()
    for path in (source / ".git" / "HEAD", source / ".git" / branch):
        assert module.depfile_escape(path.resolve()) in listed, path


@pytest.mark.parametrize("name", ["bin", "lib", "tmp"])
def test_a_user_named_like_a_system_directory_keeps_system_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    module = _generator_module()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USER", name)
    monkeypatch.setenv("USERNAME", name)
    source = tmp_path / "source"
    build = tmp_path / "build"
    cases = {
        f"/usr/{name}/tool": f"/usr/{name}/tool",
        f"-I/usr/local/{name}": f"-I/usr/local/{name}",
        f"/lib/{name}/libz.so": f"/lib/{name}/libz.so",
        f"/scratch/{name}/data": "/scratch/<user>/data",
        f"/usr/home/{name}/src": "/usr/home/<user>/src",
        f"C:\\Users\\{name}\\src": "C:\\Users\\<user>\\src",
        f"-L/usr/{name} -L/work/{name}": f"-L/usr/{name} -L/work/<user>",
    }
    for value, expected in cases.items():
        assert module._scrub_roots(value, source, build) == expected, value


def test_home_root_does_not_rewrite_absolute_paths(tmp_path: Path) -> None:
    source = _fake_source(tmp_path)
    info = tmp_path / "build" / "meson-info"
    info.mkdir(parents=True)
    marker = "/usr/lib/sbom/libfoo.so"
    (info / "intro-buildoptions.json").write_text(
        json.dumps([{"name": "prefix", "value": marker}])
    )
    for name, value in (
        ("intro-dependencies.json", []),
        ("intro-projectinfo.json", {"version": "1", "license": ["MIT"]}),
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


def _generate_with_info(
    tmp_path: Path,
    *,
    options: list,
    compilers: dict | None = None,
    dependencies: list | None = None,
) -> tuple[Path, str]:
    source = _fake_source(tmp_path)
    info = _write_info(tmp_path / "build", dependencies or [])
    (info / "intro-buildoptions.json").write_text(json.dumps(options))
    (info / "intro-compilers.json").write_text(json.dumps(compilers or {}))
    output = tmp_path / "out"
    _generate(
        output,
        info,
        source_root=source,
        environment={**os.environ, "SOURCE_DATE_EPOCH": "0"},
    )
    rendered = "\n".join(
        (output / name).read_text()
        for name in ("gpridge.cdx.json", "gpridge.spdx.json", "gpridge.spdx3.json")
    )
    return output, rendered


def test_spdx_documents_carry_the_cyclonedx_build_provenance(tmp_path: Path) -> None:
    output, _rendered = _generate_with_info(
        tmp_path,
        options=[
            {"name": "buildtype", "value": "release", "section": "core"},
            {"name": "fixture_cache", "value": "hidden-value", "section": "user"},
        ],
        compilers={"host": {"cpp": {"id": "gcc", "exelist": ["/usr/bin/g++"]}}},
    )
    cdx = json.loads((output / "gpridge.cdx.json").read_text())
    expected = _component_properties(cdx)
    source_tree = expected.pop("gpridge:source-tree-sha256")
    assert expected.pop("gpridge:source-digest-scope") == "source-tree"
    assert {
        "gpridge:git-commit",
        "gpridge:compilers",
        "gpridge:build-options",
        "gpridge:build-options-withheld",
        "gpridge:inventory",
        "gpridge:library-search-directories",
    } <= set(expected)
    prefix = "gpridge build provenance: "
    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    (described,) = [
        item["relatedSpdxElement"]
        for item in spdx["relationships"]
        if item["relationshipType"] == "DESCRIBES"
    ]
    (root,) = [item for item in spdx["packages"] if item["SPDXID"] == described]
    (spdx2,) = [
        item["comment"]
        for item in root["annotations"]
        if item["comment"].startswith(prefix)
    ]
    assert json.loads(spdx2.removeprefix(prefix)) == expected
    assert source_tree not in spdx2
    spdx3 = json.loads((output / "gpridge.spdx3.json").read_text())
    (annotation,) = [
        item
        for item in spdx3["@graph"]
        if item["type"] == "Annotation" and item["statement"].startswith(prefix)
    ]
    root_id = spdx3["@graph"][0]["rootElement"][0]
    assert annotation["subject"] == root_id
    assert json.loads(annotation["statement"].removeprefix(prefix)) == expected


def test_only_allowlisted_option_values_are_published(tmp_path: Path) -> None:
    output, rendered = _generate_with_info(
        tmp_path,
        options=[
            {"name": "buildtype", "value": "release", "section": "core"},
            {"name": "with_tests", "value": True, "section": "user"},
            {"name": "fixture_cache", "value": "hidden-value", "section": "user"},
            {"name": "rgpot:with_rpc", "value": True, "section": "user"},
            {"name": "upload_token", "value": "tok-0001", "section": "user"},
            {"name": "registry_password", "value": "pw-0002", "section": "user"},
            {
                "name": "cpp_args",
                "value": ["-O2", "-DAPI_KEY=key-0003", "-DCLIENT_SECRET=sec-0004"],
                "section": "compiler",
                "machine": "host",
            },
        ],
    )
    for secret in ("hidden-value", "tok-0001", "pw-0002", "key-0003", "sec-0004"):
        assert secret not in rendered
    properties = _component_properties(
        json.loads((output / "gpridge.cdx.json").read_text())
    )
    published = {
        item["name"]: item["value"]
        for item in json.loads(properties["gpridge:build-options"])
    }
    assert published == {
        "buildtype": "release",
        "with_tests": True,
        "cpp_args": ["-O2", "-DAPI_KEY=<redacted>", "-DCLIENT_SECRET=<redacted>"],
    }
    assert json.loads(properties["gpridge:build-options-withheld"]) == [
        "fixture_cache",
        "registry_password",
        "rgpot:with_rpc",
        "upload_token",
    ]


def test_a_secret_named_option_is_withheld_even_when_allowlisted() -> None:
    module = _generator_module()
    assert not [
        name
        for name in module.PUBLISHED_OPTIONS
        if module.SECRET_OPTION_NAME.search(name)
    ]
    published, withheld = module.published_build_options(
        [{"name": "prefix", "value": "/usr"}, {"name": "github_token", "value": "x"}],
        Path("/nonexistent-source"),
        Path("/nonexistent-build"),
        allowlist=frozenset({"prefix", "github_token"}),
    )
    assert published == [{"name": "prefix", "value": "/usr"}]
    assert withheld == ["github_token"]


def test_option_allowlist_decides_every_project_option() -> None:
    module = _generator_module()
    declared = set(
        re.findall(
            r"^option\(\s*'([^']+)'",
            (ROOT / "meson_options.txt").read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        )
    )
    assert declared
    assert declared == set(module.PROJECT_OPTIONS)
    assert set(module.PROJECT_OPTIONS) <= module.PUBLISHED_OPTIONS


def test_absolute_paths_outside_public_roots_become_placeholders(
    tmp_path: Path,
) -> None:
    libdir = tmp_path / "site" / "lib"
    libdir.mkdir(parents=True)
    (libdir / "libsite.so").write_bytes(b"site")
    output, rendered = _generate_with_info(
        tmp_path,
        options=[
            {"name": "prefix", "value": "/opt/site/prefix"},
            {"name": "libdir", "value": "lib/x86_64-linux-gnu"},
            {
                "name": "cpp_link_args",
                "value": ["-L/opt/site/lib", "-Wl,-rpath,/usr/lib/site"],
            },
        ],
        compilers={
            "host": {
                "cpp": {
                    "id": "gcc",
                    "exelist": ["/opt/toolchain/bin/g++"],
                    "linker_exelist": ["/usr/bin/g++"],
                }
            }
        },
        dependencies=[
            {"name": "site", "version": "1.0", "link_args": [f"-L{libdir}", "-lsite"]}
        ],
    )
    assert "/opt/" not in rendered
    assert str(tmp_path) not in rendered
    placeholder = r"<path-[0-9a-f]{12}>"
    cdx = json.loads((output / "gpridge.cdx.json").read_text())
    properties = _component_properties(cdx)
    published = {
        item["name"]: item["value"]
        for item in json.loads(properties["gpridge:build-options"])
    }
    assert re.fullmatch(f"{placeholder}/prefix", published["prefix"])
    assert published["libdir"] == "lib/x86_64-linux-gnu"
    linked = published["cpp_link_args"]
    assert re.fullmatch(f"-L{placeholder}/lib", linked[0])
    assert linked[1] == "-Wl,-rpath,/usr/lib/site"
    compiler = json.loads(properties["gpridge:compilers"])["host"]["cpp"]
    assert re.fullmatch(f"{placeholder}/g\\+\\+", compiler["exelist"][0])
    assert compiler["linker_exelist"] == ["/usr/bin/g++"]
    (component,) = cdx["components"]
    artifact = _properties(component)["gpridge:artifact-path"]
    assert re.fullmatch(f"{placeholder}/libsite.so", artifact)
    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    assert [item["fileName"] for item in spdx["files"]] == [artifact]
    module = _generator_module()
    assert module.redact_paths("/srv/a/libx.so") != module.redact_paths(
        "/srv/b/libx.so"
    )


def test_a_missing_robin_map_directory_is_reported_without_its_host_path(
    tmp_path: Path,
) -> None:
    module = _generator_module()
    components = module.python_components(
        {"nanobind": {"version": "2.0.0", "robin": "/opt/site/robin-map"}},
        tmp_path / "source",
        tmp_path / "build",
        hash_files=False,
    )
    reason = {item["name"]: item for item in components}["robin-map"]["version_reason"]
    assert "/opt/site" not in reason
    assert re.search(r"<path-[0-9a-f]{12}>/robin-map$", reason)


def test_spdx_identities_follow_source_date_epoch_and_repeat_for_equal_inputs(
    tmp_path: Path,
) -> None:
    source = _fake_source(tmp_path)
    info = _write_info(tmp_path / "build", [{"name": "eigen", "version": "3.4.0"}])

    def identities(tag: str, epoch: str) -> tuple[bytes, bytes, str, set[str]]:
        output = tmp_path / tag
        _generate(
            output,
            info,
            source_root=source,
            environment={**os.environ, "SOURCE_DATE_EPOCH": epoch},
        )
        spdx = (output / "gpridge.spdx.json").read_bytes()
        spdx3 = (output / "gpridge.spdx3.json").read_bytes()
        ids = {
            item["spdxId"]
            for item in json.loads(spdx3)["@graph"]
            if item.get("type") != "SoftwareAgent"
        }
        return spdx, spdx3, json.loads(spdx)["documentNamespace"], ids

    first = identities("epoch-0", "0")
    again = identities("epoch-0-again", "0")
    later = identities("epoch-1", "86400")
    assert first == again
    assert first[2] != later[2]
    assert not first[3] & later[3]
    namespace3 = {item.split("#", 1)[0] for item in first[3]}
    assert len(namespace3) == 1
    assert namespace3 != {item.split("#", 1)[0] for item in later[3]}


def test_spdx3_document_is_not_a_member_of_its_element_list(tmp_path: Path) -> None:
    output = _generate_case(tmp_path, [])
    graph = json.loads((output / "gpridge.spdx3.json").read_text())["@graph"]
    document = next(item for item in graph if item.get("type") == "SpdxDocument")
    members = document["element"]
    assert document["spdxId"] not in members
    by_id = {item["spdxId"]: item for item in graph if "spdxId" in item}
    assert all(by_id[member].get("type") != "SpdxDocument" for member in members)
    assert members == [
        item["spdxId"]
        for item in graph
        if "spdxId" in item and item.get("type") != "SpdxDocument"
    ]
    for root in document["rootElement"]:
        assert by_id[root].get("type") != "SpdxDocument"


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


@pytest.mark.slow
def test_spdx_documents_from_a_build_satisfy_the_file_and_agent_rules(
    sbom_dir: Path,
) -> None:
    spdx = json.loads((sbom_dir / "gpridge.spdx.json").read_text())
    assert _spdx23_missing_fields(spdx) == []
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
            / "gpridge"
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


def test_embedded_digest_requires_installed_documents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    try:
        module = _load_build_info()
        monkeypatch.delenv("GPRIDGE_SBOM_DIR", raising=False)
        monkeypatch.setattr(module, "sbom_directories", lambda *_a, **_k: [tmp_path])
        with pytest.raises(module.SbomLookupError, match="no complete installed SBOM"):
            module._select_documents("0" * 64)
    finally:
        sys.path.pop(0)


def test_importing_build_info_returns_the_module() -> None:
    import types

    sys.path.insert(0, str(ROOT / "python"))
    try:
        sys.modules.pop("gpridge", None)
        sys.modules.pop("gpridge.build_info", None)
        import gpridge
        import gpridge.build_info

        assert isinstance(gpridge.build_info, types.ModuleType)
        assert callable(gpridge.build_info.read_build_info)
    finally:
        sys.path.pop(0)


def test_extension_exports_build_info_from_the_digest_header() -> None:
    text = (ROOT / "python" / "gpridge" / "_core.cpp").read_text(encoding="utf-8")
    assert '#include "gpr_sbom_digest.h"' in text
    assert '"build_info"' in text
    assert "GPR_SBOM_SHA256" in text
    assert "GPR_SOURCE_DATE_EPOCH" in text
    stub = (ROOT / "python" / "gpridge" / "_core.pyi").read_text(encoding="utf-8")
    assert "def build_info(" in stub


def test_c_library_marker_embeds_digest_and_epoch() -> None:
    text = (ROOT / "gpr" / "capi" / "gpridge_c.cpp").read_text(encoding="utf-8")
    marker = text[text.index("static const char gpr_sbom_marker[]") :]
    marker = marker[: marker.index("static const char* volatile")]
    assert "GPR_SBOM_SHA256=" in marker
    assert "GPR_SOURCE_DATE_EPOCH=" in marker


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


def test_source_distribution_does_not_require_compiled_archives(
    tmp_path: Path,
) -> None:
    module = _generator_module()
    source, project = _subproject_fixture(tmp_path)
    metadata = module.SubprojectMetadata(source, project)
    missing = tmp_path / "unbuilt" / "libanneal_core.a"
    (component,) = module.components_from_manifest(
        [
            {
                "name": "anneal-core",
                "subproject": "anneal",
                "crate": "anneal-core",
                "path": str(missing),
            }
        ],
        source,
        tmp_path,
        metadata,
        hash_files=False,
    )
    assert component["version"] == "0.12.0"
    assert component["license"] == "Apache-2.0 OR MIT"
    assert component["files"] == []
    assert "sha256" not in component
    (external,) = module.collect_components(
        [
            {
                "name": "anneal-core",
                "version": "0.1.0",
                "type": "internal",
                "link_args": [str(missing)],
            }
        ],
        source,
        tmp_path,
        hash_files=False,
    )
    assert external["files"] == []


def _component_inventory(document: dict) -> set[tuple[str, str, str]]:
    return {
        (
            item["name"],
            item.get("version", ""),
            (item.get("licenses") or [{}])[0].get("expression", ""),
        )
        for item in document["components"]
    }


def test_source_distribution_does_not_install_the_digest_header(
    tmp_path: Path,
) -> None:
    source = _fake_source(tmp_path)
    build = tmp_path / "build"
    _write_info(build, [])
    (build / "sbom-in-tree-libraries.json").write_text("[]\n", encoding="utf-8")
    (build / "sbom-mode.txt").write_text("enabled\n", encoding="utf-8")
    dist = tmp_path / "dist"
    dist.mkdir()
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "dist_sbom.py")],
        check=True,
        env={
            **os.environ,
            "MESON_DIST_ROOT": str(dist),
            "MESON_SOURCE_ROOT": str(source),
            "MESON_BUILD_ROOT": str(build),
            "SOURCE_DATE_EPOCH": "0",
        },
    )
    share = dist / "share" / "gpridge" / "sbom"
    assert (share / "gpridge.cdx.json").is_file()
    assert not (share / "gpr_sbom_digest.h").exists()
    assert not list(share.glob("*.h"))


@pytest.mark.slow
def test_source_distribution_lists_the_build_components(
    sbom_build: Path, tmp_path: Path
) -> None:
    dist = tmp_path / "dist"
    dist.mkdir()
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "dist_sbom.py")],
        check=True,
        env={
            **os.environ,
            "MESON_DIST_ROOT": str(dist),
            "MESON_SOURCE_ROOT": str(ROOT),
            "MESON_BUILD_ROOT": str(sbom_build),
        },
    )
    build = json.loads((sbom_build / "gpridge.cdx.json").read_text())
    for copy in (
        dist / "share" / "gpridge" / "sbom" / "gpridge.cdx.json",
        dist / "python" / "gpridge" / "sbom" / "gpridge.cdx.json",
    ):
        source_document = json.loads(copy.read_text())
        assert _component_inventory(source_document) == _component_inventory(build)
        assert all(not item.get("hashes") for item in source_document["components"])
    manifest = json.loads((sbom_build / "sbom-in-tree-libraries.json").read_text())
    names = {item["name"] for item in source_document["components"]}
    assert {entry["name"] for entry in manifest} <= names
    share = dist / "share" / "gpridge" / "sbom"
    assert not (share / "gpr_sbom_digest.h").exists()
    assert not list(share.glob("*.h"))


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
    source = _fake_source(tmp_path)
    missing = tmp_path / "build" / "libminimage.a"
    metadata = module.SubprojectMetadata(source, {"version": "1"})
    with pytest.raises(module.InTreeArtifactMissing, match="minimage"):
        module.components_from_manifest(
            [{"name": "minimage", "subproject": "", "path": str(missing)}],
            source,
            tmp_path / "build",
            metadata,
        )


def test_manifest_crate_missing_from_the_lock_is_unknown_with_a_reason(
    tmp_path: Path,
) -> None:
    module = _generator_module()
    source, project = _subproject_fixture(tmp_path)
    library = tmp_path / "librgmin.a"
    library.write_bytes(b"rgmin")
    metadata = module.SubprojectMetadata(source, project)
    (component,) = module.components_from_manifest(
        [
            {
                "name": "rgmin",
                "subproject": "anneal",
                "crate": "rgmin",
                "path": str(library),
            }
        ],
        source,
        tmp_path,
        metadata,
    )
    assert component["version"] == "NOASSERTION"
    assert component["version_reason"] == "anneal/Cargo.lock has no rgmin package"


def _generate_manifest_case(tmp_path: Path, dependencies: list, library: bytes) -> Path:
    source = _fake_source(tmp_path)
    build = tmp_path / "build"
    info = _write_info(build, dependencies)
    artifact = build / "libmanifest.a"
    artifact.write_bytes(library)
    manifest = build / "sbom-in-tree-libraries.json"
    manifest.write_text(
        json.dumps(
            [{"name": "manifest-lib", "version": "1.2.3", "path": str(artifact)}]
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
    return output


def test_manifest_components_are_present_in_all_sbom_formats(tmp_path: Path) -> None:
    output = _generate_manifest_case(tmp_path, [], b"manifest-library")
    cdx = json.loads((output / "gpridge.cdx.json").read_text())
    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    spdx3 = json.loads((output / "gpridge.spdx3.json").read_text())
    assert {item["name"] for item in cdx["components"]} == {"manifest-lib"}
    assert "manifest-lib" in {item["name"] for item in spdx["packages"]}
    assert "manifest-lib" in {
        item["name"] for item in spdx3["@graph"] if "name" in item
    }


def test_a_manifest_component_keeps_the_link_edges_of_the_dependency_it_replaces(
    tmp_path: Path,
) -> None:
    libdir = tmp_path / "lib"
    libdir.mkdir()
    for name in ("manifest", "z"):
        (libdir / f"lib{name}.so").write_bytes(name.encode())
    output = _generate_manifest_case(
        tmp_path,
        [
            {
                "name": "manifest-lib",
                "version": "1.2.3",
                "link_args": [f"-L{libdir}", "-lmanifest", "-lz", "-lmissing"],
            }
        ],
        b"manifest-library",
    )
    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    assert _spdx2_edges(spdx) == {
        ("DOCUMENT", "DESCRIBES", "fixture"),
        ("fixture", "DEPENDS_ON", "manifest-lib"),
        ("manifest-lib", "CONTAINS", "libmanifest.a"),
        ("manifest-lib", "DEPENDS_ON", "libz.so"),
    }
    (package,) = [item for item in spdx["packages"] if item["name"] == "manifest-lib"]
    assert "unresolved-link-names: -lmissing" in package["comment"]
    cdx = json.loads((output / "gpridge.cdx.json").read_text())
    (component,) = [item for item in cdx["components"] if item["type"] == "library"]
    assert (
        component["hashes"][0]["content"]
        == hashlib.sha256(b"manifest-library").hexdigest()
    )
    (libz,) = [item for item in cdx["components"] if item["type"] == "file"]
    assert libz["name"].endswith("/libz.so")
    assert {"ref": component["bom-ref"], "dependsOn": [libz["bom-ref"]]} in cdx[
        "dependencies"
    ]
    spdx3 = json.loads((output / "gpridge.spdx3.json").read_text())
    assert _spdx3_edges(spdx3) == {
        ("fixture", "dependsOn", "manifest-lib"),
        ("manifest-lib", "contains", "libmanifest.a"),
        ("manifest-lib", "dependsOn", "libz.so"),
    }


def test_a_replacement_without_an_artifact_cannot_take_link_edges() -> None:
    module = _generator_module()
    linked = [{"relative": f"lib/lib{name}.so"} for name in ("own", "z")]
    by_name = {"robin-map": {"name": "robin-map", "files": linked}}
    with pytest.raises(module.InTreeArtifactMissing, match="libraries robin-map links"):
        module.replace_component(by_name, {"name": "robin-map", "files": []})


def test_write_if_changed_preserves_generated_mtime(tmp_path: Path) -> None:
    module = _generator_module()
    output = tmp_path / "generated"
    module.write_if_changed(output, b"stable")
    before = output.stat().st_mtime_ns
    module.write_if_changed(output, b"stable")
    assert output.stat().st_mtime_ns == before
    module.write_if_changed(output, b"changed")
    assert output.read_bytes() == b"changed"


def test_anneal_pin_is_not_patched() -> None:
    wrap = (ROOT / "subprojects" / "anneal.wrap").read_text(encoding="utf-8")
    assert re.search(r"(?m)^\s*diff_files\s*=", wrap) is None
    assert re.search(r"(?m)^\s*patch_directory\s*=", wrap) is None
    assert not (
        ROOT / "subprojects" / "packagefiles" / "anneal" / "deterministic-archive.patch"
    ).exists()
    build = (ROOT / "meson.build").read_text(encoding="utf-8")
    assert "anneal_archive = anneal_project.get_variable('anneal_cargo')" in build
    assert "anneal-deterministic-archive" not in build
    assert "--enable-deterministic-archives" not in build
    assert "cbindgen_outside_source.py" not in build
    assert not (ROOT / "scripts" / "cbindgen_outside_source.py").exists()


def test_anneal_consumers_share_the_subproject_header() -> None:
    build = (ROOT / "meson.build").read_text(encoding="utf-8")
    assert "anneal_header = anneal_project.get_variable('anneal_header_build')" in build
    assert "cinstall_targets += anneal_header" in build
    assert "sources: anneal_header" in build
    assert re.search(r"override_find_program\(\s*'cbindgen'", build) is None


def _require_git_checkout(subprojects: Path, name: str) -> Path:
    """The git checkout of a wrap, or a test failure.

    The callers check the checkout's git state after the session build has
    fetched the wrap. A source archive ships no ``.git`` and a wrap that is
    not ``[wrap-git]`` has none, so those tests fail there; they need a
    repository clone with the git wrap.
    """
    checkout = subprojects / name
    if (checkout / ".git").is_dir():
        return checkout
    wrap = subprojects / f"{name}.wrap"
    if wrap.is_file() and "[wrap-git]" in wrap.read_text(encoding="utf-8"):
        pytest.fail(f"{name} is a git wrap but {checkout} is not a git checkout")
    pytest.fail(f"{wrap} is not a [wrap-git] wrap, so {checkout} has no git state")


@pytest.mark.parametrize("ci", ["true", None])
@pytest.mark.parametrize(
    "wrap", ["[wrap-git]\nurl = https://example\n", "[wrap-file]\n", None]
)
def test_missing_git_wrap_checkout_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ci: str | None, wrap: str | None
) -> None:
    (tmp_path / "anneal").mkdir()
    if wrap is not None:
        (tmp_path / "anneal.wrap").write_text(wrap)
    if ci is None:
        monkeypatch.delenv("CI", raising=False)
    else:
        monkeypatch.setenv("CI", ci)
    try:
        _require_git_checkout(tmp_path, "anneal")
        outcome: type[BaseException] | None = None
    except (pytest.fail.Exception, pytest.skip.Exception) as exc:
        outcome = type(exc)
    assert outcome is pytest.fail.Exception
    (tmp_path / "anneal" / ".git").mkdir()
    assert _require_git_checkout(tmp_path, "anneal") == tmp_path / "anneal"


def test_python_test_extra_installs_the_session_build_tools() -> None:
    import tomllib

    extra = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["optional-dependencies"]["test"]
    names = {re.split(r"[<>=!~ \[]", item, maxsplit=1)[0].lower() for item in extra}
    assert {"meson", "ninja", "jsonschema", "pytest", "spdx-tools"} <= names


@pytest.mark.slow
def test_anneal_checkout_stays_clean(sbom_build: Path) -> None:
    anneal = _require_git_checkout(ROOT / "subprojects", "anneal")
    target = "subprojects/anneal/anneal-core.h"
    header = sbom_build / target
    assert header.is_file()
    assert header.resolve().is_relative_to(sbom_build.resolve())
    assert not header.resolve().is_relative_to(anneal.resolve())
    content = header.read_bytes()
    assert b"gpr_bq_" not in content
    for symbol in (
        b"anneal_box_config_default",
        b"anneal_box_minimize",
        b"anneal_core_version",
        b"anneal_last_error",
    ):
        assert symbol + b"(" in content
    modified = header.stat().st_mtime_ns
    subprocess.run(
        ["ninja", "-C", str(sbom_build), target],
        check=True,
        env=_sbom_environment(),
    )
    assert header.read_bytes() == content
    assert header.stat().st_mtime_ns == modified
    assert not (sbom_build / "anneal-header-outside-source").exists()
    diff = subprocess.run(
        ["git", "-C", str(anneal), "diff", "--quiet", "HEAD", "--"],
        capture_output=True,
    )
    status = subprocess.run(
        ["git", "-C", str(anneal), "status", "--short"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert diff.returncode == 0, status.stdout
    assert "meson_cargo_build.py" not in status.stdout
    assert "include/anneal-core.h" not in status.stdout
    assert not (anneal / "include" / "anneal-core.h").exists()
    assert not status.stdout, status.stdout


@pytest.mark.slow
@pytest.mark.parametrize(
    ("compiler", "language", "standard"), [("CC", "c", "c11"), ("CXX", "c++", "c++20")]
)
@pytest.mark.parametrize("anneal_first", [True, False])
def test_anneal_header_and_gpridge_c_api_compile_together(
    sbom_build: Path, compiler: str, language: str, standard: str, anneal_first: bool
) -> None:
    headers = ["anneal-core.h", "gpridge_c.h"]
    if not anneal_first:
        headers.reverse()
    default = "cc" if language == "c" else "c++"
    subprocess.run(
        [
            *shlex.split(os.environ.get(compiler, default)),
            f"-std={standard}",
            "-Werror",
            "-fsyntax-only",
            "-I",
            str(sbom_build / "subprojects" / "anneal"),
            "-I",
            str(ROOT / "subprojects" / "anneal" / "include"),
            "-I",
            str(ROOT / "gpr" / "capi"),
            "-x",
            language,
            "-",
        ],
        input="".join(f"#include <{name}>\n" for name in headers),
        text=True,
        check=True,
        env=_sbom_environment(),
    )


@pytest.mark.slow
def test_clean_parallel_build_hashes_in_tree_libraries(sbom_build: Path) -> None:
    # The session build is the one clean parallel build (ninja -j64).
    # An incremental rebuild must not rewrite the document. The anneal
    # archive's ar header is the deterministic form, so the clock cannot
    # change its hash.
    document_bytes = (sbom_build / "gpridge.cdx.json").read_bytes()
    subprocess.run(
        ["ninja", "-C", str(sbom_build), "-j", "64", "gpridge.cdx.json"],
        check=True,
        env=_sbom_environment(),
    )
    assert (sbom_build / "gpridge.cdx.json").read_bytes() == document_bytes
    ninja_text = (sbom_build / "build.ninja").read_text(
        encoding="utf-8", errors="replace"
    )
    sbom_edge = next(
        line
        for line in ninja_text.splitlines()
        if line.startswith("build gpridge.cdx.json ")
    )
    assert "libminimage" in sbom_edge
    manifest = json.loads(
        (sbom_build / "sbom-in-tree-libraries.json").read_text(encoding="utf-8")
    )
    document = json.loads(document_bytes)
    by_name = {item["name"]: item for item in document["components"]}
    assert "minimage" in by_name
    assert "rgpot" in by_name
    anneal_archive: Path | None = None
    for entry in manifest:
        component = by_name[entry["name"]]
        library = Path(entry["path"])
        assert library.is_file()
        assert library.resolve().is_relative_to(sbom_build.resolve())
        digest = hashlib.sha256(library.read_bytes()).hexdigest()
        assert component["hashes"][0]["content"] == digest
        origin = next(
            item["value"]
            for item in component["properties"]
            if item["name"] == "gpridge:artifact-origin"
        )
        assert origin == "in-tree"
        if entry["name"] == "anneal-core":
            anneal_archive = library
    assert anneal_archive is not None
    listing = subprocess.run(
        ["ar", "tv", str(anneal_archive)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert listing
    for line in listing.splitlines():
        assert line.split()[1] == "0/0", line


def _assert_license_known_or_omitted(component: dict) -> None:
    """A CycloneDX license is a real expression, or absent when unknown."""
    props = {item["name"]: item["value"] for item in component.get("properties") or []}
    licenses = component.get("licenses")
    if licenses:
        assert licenses[0]["expression"] not in {"", "NOASSERTION"}
    else:
        assert props.get("gpridge:artifact-origin") == "system", component["name"]


def _properties(component: dict) -> dict[str, str]:
    return {item["name"]: item["value"] for item in component.get("properties") or []}


_DL_AND_THREADS = [
    {"name": "dl", "type": "builtin", "version": "unknown", "link_args": []},
    {
        "name": "threads",
        "type": "system",
        "version": "unknown",
        "link_args": ["-pthread"],
    },
]


def _versions(output: Path) -> dict[str, tuple]:
    cdx = json.loads((output / "gpridge.cdx.json").read_text())
    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    graph = json.loads((output / "gpridge.spdx3.json").read_text())["@graph"]
    return {
        item["name"]: (
            item.get("version"),
            next(
                p["versionInfo"] for p in spdx["packages"] if p["name"] == item["name"]
            ),
            next(
                p.get("software_packageVersion")
                for p in graph
                if p.get("type") == "software_Package" and p["name"] == item["name"]
            ),
        )
        for item in cdx["components"]
    }


def test_unknown_version_dependency_is_kept_with_a_reason(tmp_path: Path) -> None:
    output = _generate_case(tmp_path, _DL_AND_THREADS)
    cdx = json.loads((output / "gpridge.cdx.json").read_text())
    by_name = {item["name"]: item for item in cdx["components"]}
    assert set(by_name) == {"dl", "threads"}
    assert _versions(output) == {
        "dl": (None, "NOASSERTION", None),
        "threads": (None, "NOASSERTION", None),
    }
    for name, kind in (("dl", "builtin"), ("threads", "system")):
        component = by_name[name]
        assert component["purl"] == f"pkg:generic/{name}"
        reason = _properties(component)["gpridge:version-unknown-reason"]
        assert reason == f"Meson reports no version for the {kind} dependency {name}"
        assert "gpridge:header-only" not in _properties(component)
    for name in ("gpridge.cdx.json", "gpridge.spdx.json", "gpridge.spdx3.json"):
        assert '"unknown"' not in (output / name).read_text(), name
    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    comments = {item["name"]: item.get("comment", "") for item in spdx["packages"]}
    assert "version-unknown-reason" in comments["dl"]
    spdx3 = json.loads((output / "gpridge.spdx3.json").read_text())
    described = {
        item["name"]: item.get("description", "")
        for item in spdx3["@graph"]
        if item.get("type") == "software_Package"
    }
    assert described["threads"].startswith("No version:")


def test_dl_and_threads_take_the_linked_glibc_release(tmp_path: Path) -> None:
    libc = tmp_path / "sysroot" / "libc.so.6"
    libc.parent.mkdir()
    libc.write_bytes(
        b"\x7fELF\0GNU C Library (Fixture GLIBC 2.39-0) stable release version 2.39.\0"
    )
    driver = tmp_path / "cc"
    driver.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        f"  -print-file-name=libc.so.6) echo {libc} ;;\n"
        f"  -print-search-dirs) echo 'libraries: ={tmp_path / 'none'}' ;;\n"
        "  *) exit 1 ;;\n"
        "esac\n"
    )
    driver.chmod(0o755)
    output = _generate_case(tmp_path, _DL_AND_THREADS)
    (tmp_path / "build" / "meson-info" / "intro-compilers.json").write_text(
        json.dumps({"host": {"c": {"id": "gcc", "exelist": [str(driver)]}}})
    )
    output = tmp_path / "with-libc"
    _generate(
        output,
        tmp_path / "build" / "meson-info",
        source_root=tmp_path / "source",
        environment={**os.environ, "SOURCE_DATE_EPOCH": "0"},
    )
    assert _versions(output) == {
        "dl": ("2.39", "2.39", "2.39"),
        "threads": ("2.39", "2.39", "2.39"),
    }
    cdx = json.loads((output / "gpridge.cdx.json").read_text())
    for item in cdx["components"]:
        properties = _properties(item)
        assert properties["gpridge:version-source"] == "glibc-release"
        assert "gpridge:version-unknown-reason" not in properties
        assert item["purl"] == f"pkg:generic/{item['name']}@2.39"
    module = _generator_module()
    libc.write_bytes(b"\x7fELF\0musl libc\0")
    host = {"host": {"c": {"exelist": [str(driver)]}}}
    assert module.libc_release(host) is None
    assert module.libc_release({}) is None


def test_linker_state_selects_the_archive_or_the_shared_object(
    tmp_path: Path,
) -> None:
    module = _generator_module()
    libdir = tmp_path / "lib"
    libdir.mkdir()
    for name in ("foo", "bar"):
        (libdir / f"lib{name}.so").write_bytes(f"{name}-shared".encode())
        (libdir / f"lib{name}.a").write_bytes(f"{name}-static".encode())
    (libdir / "libexact.so").write_bytes(b"exact-shared")
    (libdir / "libexact.a").write_bytes(b"exact-static")
    (libdir / "libversioned.so.1").write_bytes(b"versioned")
    unresolved: list[str] = []
    resolved = module.resolve_libraries(
        {
            "name": "foo",
            "link_args": [
                f"-L{libdir}",
                "-Wl,-Bstatic",
                "-lfoo",
                "-Wl,-Bdynamic",
                "-lbar",
                "-l:libexact.a",
                "-lversioned",
            ],
        },
        system_dirs=(),
        unresolved=unresolved,
    )
    assert [path.read_bytes() for path in resolved] == [
        b"foo-static",
        b"bar-shared",
        b"exact-static",
    ]
    assert unresolved == ["-lversioned"]


def test_combined_wl_group_switches_static_per_library(tmp_path: Path) -> None:
    module = _generator_module()
    libdir = tmp_path / "lib"
    libdir.mkdir()
    for name in ("foo", "bar"):
        (libdir / f"lib{name}.so").write_bytes(f"{name}-shared".encode())
        (libdir / f"lib{name}.a").write_bytes(f"{name}-static".encode())
    resolved = module.resolve_libraries(
        {
            "name": "foo",
            "link_args": [
                f"-L{libdir}",
                "-Wl,-Bstatic,-lfoo,-Bdynamic,-lbar",
            ],
        },
        system_dirs=(),
    )
    assert [path.read_bytes() for path in resolved] == [
        b"foo-static",
        b"bar-shared",
    ]


def test_unresolved_link_name_is_recorded_not_dropped(tmp_path: Path) -> None:
    libdir = tmp_path / "lib"
    libdir.mkdir()
    (libdir / "libpresent.so").write_bytes(b"present")
    output = _generate_case(
        tmp_path,
        [
            {
                "name": "present",
                "type": "pkgconfig",
                "version": "1.0",
                "link_args": [f"-L{libdir}", "-lpresent", "-labsent"],
            }
        ],
    )
    cdx = json.loads((output / "gpridge.cdx.json").read_text())
    (component,) = cdx["components"]
    assert json.loads(_properties(component)["gpridge:unresolved-link-names"]) == [
        "-labsent"
    ]


def test_compiler_search_directories_come_from_the_recorded_driver() -> None:
    module = _generator_module()
    compiler = shutil.which("gcc") or shutil.which("cc")
    if compiler is None:
        pytest.fail("a C compiler is required to configure gpridge")
    directories = module.compiler_search_directories(
        {"host": {"c": {"id": "gcc", "exelist": [compiler]}}}
    )
    assert directories
    expected = subprocess.run(
        [compiler, "-print-search-dirs"], check=True, capture_output=True, text=True
    ).stdout
    line = next(item for item in expected.splitlines() if item.startswith("libraries:"))
    first = os.path.normpath(line.split(":", 1)[1].strip().lstrip("=").split(":")[0])
    assert directories[0] == first
    assert module.compiler_search_directories({}) is None


def _license_inventories(output: Path) -> tuple[dict, dict, dict]:
    cdx = json.loads((output / "gpridge.cdx.json").read_text())
    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    spdx3 = json.loads((output / "gpridge.spdx3.json").read_text())
    cyclonedx = {
        item["name"]: (item.get("licenses") or [{}])[0].get("expression")
        for item in cdx["components"]
    }
    cyclonedx[cdx["metadata"]["component"]["name"]] = (
        cdx["metadata"]["component"].get("licenses") or [{}]
    )[0].get("expression")
    curated = {
        item["name"]
        for item in cdx["components"]
        if _properties(item).get("gpridge:license-source") == "curated"
    }
    spdx2 = {}
    for item in spdx["packages"]:
        declared = item["licenseDeclared"]
        concluded = item["licenseConcluded"]
        if item["name"] in curated:
            assert declared == "NOASSERTION", item
            spdx2[item["name"]] = concluded
        else:
            assert concluded == "NOASSERTION", item
            spdx2[item["name"]] = None if declared == "NOASSERTION" else declared
    graph = spdx3["@graph"]
    names = {
        item["spdxId"]: item["name"]
        for item in graph
        if item.get("type") == "software_Package"
    }
    expressions = {
        item["spdxId"]: item["simplelicensing_licenseExpression"]
        for item in graph
        if item.get("type") == "simplelicensing_LicenseExpression"
    }
    declared = {name: None for name in names.values()}
    concluded = dict(declared)
    for item in graph:
        if item.get("type") != "Relationship":
            continue
        kind = item["relationshipType"]
        if kind in {"hasDeclaredLicense", "hasConcludedLicense"}:
            (target,) = item["to"]
            bucket = declared if kind == "hasDeclaredLicense" else concluded
            bucket[names[item["from"]]] = expressions[target]
    for name in names.values():
        if name in curated:
            assert declared[name] is None, name
        else:
            assert concluded[name] is None, name
    effective = {
        name: concluded[name] if name in curated else declared[name]
        for name in names.values()
    }
    return cyclonedx, spdx2, effective


def test_spdx3_carries_the_licenses_of_cyclonedx_and_spdx2(tmp_path: Path) -> None:
    libdir = tmp_path / "lib"
    libdir.mkdir()
    (libdir / "libopenblas.so").write_bytes(b"openblas")
    output = _generate_case(
        tmp_path,
        [
            {
                "name": "openblas",
                "type": "pkgconfig",
                "version": "0.3.26",
                "link_args": [str(libdir / "libopenblas.so")],
            },
            {"name": "mystery", "type": "pkgconfig", "version": "1", "link_args": []},
        ],
    )
    cyclonedx, spdx2, spdx3 = _license_inventories(output)
    assert cyclonedx == spdx2 == spdx3
    assert spdx3["openblas"] == "BSD-3-Clause"
    assert spdx3["mystery"] is None
    assert spdx3["gpridge"] == "MIT"


def test_curated_licenses_are_concluded_and_metadata_licenses_declared(
    tmp_path: Path,
) -> None:
    output = _generate_case(
        tmp_path,
        [
            {
                "name": "openblas",
                "type": "pkgconfig",
                "version": "0.3.26",
                "link_args": [],
            },
            {
                "name": "stated",
                "type": "pkgconfig",
                "version": "1",
                "license": "Zlib",
                "link_args": [],
            },
            {"name": "mystery", "type": "pkgconfig", "version": "1", "link_args": []},
        ],
    )
    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    fields = {
        item["name"]: (item["licenseDeclared"], item["licenseConcluded"])
        for item in spdx["packages"]
    }
    assert fields == {
        "gpridge": ("MIT", "NOASSERTION"),
        "openblas": ("NOASSERTION", "BSD-3-Clause"),
        "stated": ("Zlib", "NOASSERTION"),
        "mystery": ("NOASSERTION", "NOASSERTION"),
    }
    graph = json.loads((output / "gpridge.spdx3.json").read_text())["@graph"]
    names = {item["spdxId"]: item["name"] for item in graph if "name" in item}
    expressions = {
        item["spdxId"]: item["simplelicensing_licenseExpression"]
        for item in graph
        if item.get("type") == "simplelicensing_LicenseExpression"
    }
    links = sorted(
        (names[item["from"]], item["relationshipType"], expressions[item["to"][0]])
        for item in graph
        if item.get("relationshipType") in {"hasDeclaredLicense", "hasConcludedLicense"}
    )
    assert links == [
        ("gpridge", "hasDeclaredLicense", "MIT"),
        ("openblas", "hasConcludedLicense", "BSD-3-Clause"),
        ("stated", "hasDeclaredLicense", "Zlib"),
    ]
    cdx = json.loads((output / "gpridge.cdx.json").read_text())
    sources = {
        item["name"]: _properties(item).get("gpridge:license-source")
        for item in cdx["components"]
    }
    assert sources == {
        "openblas": "curated",
        "stated": "dependency-metadata",
        "mystery": None,
    }


@pytest.mark.slow
def test_build_sbom_licenses_agree_across_formats(sbom_dir: Path) -> None:
    cyclonedx, spdx2, spdx3 = _license_inventories(sbom_dir)
    assert cyclonedx == spdx2 == spdx3


def _assert_cargo_library(
    build: Path, components: dict, entries: dict, name: str, crate: str, directory: Path
) -> None:
    import tomllib

    with (ROOT / "subprojects" / crate / "Cargo.lock").open("rb") as lock:
        packages = tomllib.load(lock)["package"]
    (version,) = [
        pkg["version"]
        for pkg in packages
        if pkg["name"] == crate and "source" not in pkg
    ]
    entry = entries[name]
    assert entry["subproject"] == entry["crate"] == crate
    artifact = Path(entry["path"]).resolve()
    assert artifact.is_relative_to(build.resolve())
    assert artifact.parent == directory.resolve()
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    component = components[name]
    assert component["version"] == version
    assert component["hashes"] == [{"alg": "SHA-256", "content": digest}]
    properties = _properties(component)
    assert properties["gpridge:version-source"] == "cargo-lock"
    assert properties["gpridge:meson-subproject"] == crate
    assert properties["gpridge:artifact-origin"] == "in-tree"
    assert Path(properties["gpridge:artifact-path"]).name == artifact.name


@pytest.mark.slow
def test_build_sbom_records_neighbour_libraries(sbom_build: Path) -> None:
    document = json.loads((sbom_build / "gpridge.cdx.json").read_text())
    by_name = {item["name"]: item for item in document["components"]}
    manifest = json.loads((sbom_build / "sbom-in-tree-libraries.json").read_text())
    entries = {entry["name"]: entry for entry in manifest}
    assert "vesin" not in by_name
    assert "vesin" not in entries
    for name in ("linkcell", "minimage"):
        _assert_cargo_library(
            sbom_build, by_name, entries, name, name, sbom_build / "subprojects" / name
        )


@pytest.mark.slow
def test_build_sbom_in_tree_components_carry_a_known_license(sbom_build: Path) -> None:
    document = json.loads((sbom_build / "gpridge.cdx.json").read_text())
    in_tree = [
        item
        for item in document["components"]
        if _properties(item).get("gpridge:artifact-origin") == "in-tree"
    ]
    manifest = json.loads((sbom_build / "sbom-in-tree-libraries.json").read_text())
    assert {entry["name"] for entry in manifest} <= {item["name"] for item in in_tree}
    for item in in_tree:
        assert item["licenses"][0]["expression"] != "NOASSERTION", item["name"]
        assert _properties(item)["gpridge:license-source"], item["name"]


@pytest.mark.slow
def test_build_sbom_lists_every_configured_subproject(sbom_build: Path) -> None:
    project = json.loads(
        (sbom_build / "meson-info" / "intro-projectinfo.json").read_text()
    )
    configured = {item["name"] for item in project["subprojects"]}
    assert configured
    document = json.loads((sbom_build / "gpridge.cdx.json").read_text())
    listed = {
        _properties(item).get("gpridge:meson-subproject")
        for item in document["components"]
    }
    assert configured <= listed, configured - listed


def test_depfile_lists_the_in_tree_manifest(tmp_path: Path) -> None:
    source = _fake_source(tmp_path)
    info = _write_info(tmp_path / "build", [])
    manifest = tmp_path / "build" / "sbom-in-tree-libraries.json"
    manifest.write_text("[]\n")
    output = tmp_path / "out"
    depfile = tmp_path / "gpridge-sbom.d"
    _generate(
        output,
        info,
        source_root=source,
        environment={**os.environ, "SOURCE_DATE_EPOCH": "0"},
        manifest=manifest,
        extra=("--depfile", str(depfile)),
    )
    module = _generator_module()
    assert module.depfile_escape(manifest.resolve()) in depfile.read_text().split()


def test_depfile_uses_the_compiler_openmp_runtime(tmp_path: Path) -> None:
    source = _fake_source(tmp_path)
    libdir = tmp_path / "lib"
    libdir.mkdir()
    (libdir / "libgomp.so").write_bytes(b"gomp")
    (libdir / "libomp.so").write_bytes(b"omp")
    info = tmp_path / "build" / "meson-info"
    info.mkdir(parents=True)
    (info / "intro-dependencies.json").write_text(
        json.dumps(
            [
                {
                    "name": "openmp",
                    "version": "unknown",
                    "link_args": [f"-L{libdir}", "-fopenmp"],
                }
            ]
        )
    )
    (info / "intro-projectinfo.json").write_text(
        json.dumps({"version": "1", "license": ["MIT"]})
    )
    (info / "intro-compilers.json").write_text(
        json.dumps({"host": {"cpp": {"id": "clang"}}})
    )
    (info / "intro-buildoptions.json").write_text("[]")
    (info / "intro-targets.json").write_text("[]")
    output = tmp_path / "out"
    depfile = tmp_path / "gpridge-sbom.d"
    _generate(
        output,
        info,
        source_root=source,
        environment={**os.environ, "SOURCE_DATE_EPOCH": "0"},
        extra=("--depfile", str(depfile)),
    )
    module = _generator_module()
    text = depfile.read_text(encoding="utf-8")
    assert module.depfile_escape((libdir / "libomp.so").resolve()) in text.split()
    assert "libgomp" not in text


def test_build_info_stub_body_is_an_ellipsis() -> None:
    tree = ast.parse((ROOT / "python" / "gpridge" / "_core.pyi").read_text())
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "build_info"
    ]
    assert len(functions) == 1
    assert any(
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis
        for stmt in functions[0].body
    )


def test_every_sbom_script_is_wired_into_the_build() -> None:
    wiring = "\n".join(
        (ROOT / name).read_text(encoding="utf-8")
        for name in ("meson.build", "python/meson.build", "tests/meson.build")
    )
    scripts = sorted((ROOT / "scripts").glob("*sbom*.py"))
    assert scripts
    for script in scripts:
        assert f"scripts/{script.name}" in wiring, script.name


def test_license_file_honours_spdx_identifier_headers(tmp_path: Path) -> None:
    module = _generator_module()
    directory = tmp_path / "ira"
    directory.mkdir()
    (directory / "LICENSE.txt").write_text(
        "SPDX-License-Identifier: Apache-2.0\n"
        "SPDX-License-Identifier: GPL-3.0-or-later\n",
        encoding="utf-8",
    )
    (directory / "meson.build").write_text(
        "## SPDX-License-Identifier: GPL-3.0-or-later AND Apache-2.0\n"
        "project('ira', ['c', 'fortran'], version: '2.2.0')\n",
        encoding="utf-8",
    )
    assert module._license_file_title(directory) == "Apache-2.0 AND GPL-3.0-or-later"
    (directory.parent / "ira.wrap").write_text(
        "[wrap-git]\ndirectory = ira\nrevision = abc\n",
        encoding="utf-8",
    )
    metadata = module.SubprojectMetadata(
        directory.parent,
        {
            "version": "1.2.3",
            "subproject_dir": ".",
            "subprojects": [{"name": "ira", "version": "2.2.0"}],
        },
    )
    assert metadata.license("ira") == (
        "GPL-3.0-or-later AND Apache-2.0",
        "spdx-header",
    )


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        (["MIT OR Apache-2.0", "BSD-3-Clause"], "(MIT OR Apache-2.0) AND BSD-3-Clause"),
        (["BSD-3-Clause", "MIT OR Apache-2.0"], "BSD-3-Clause AND (MIT OR Apache-2.0)"),
        (["MIT-0 OR Apache-2.0", "MIT"], "(MIT-0 OR Apache-2.0) AND MIT"),
        (["(MIT OR Apache-2.0) AND Zlib", "Zlib"], "(MIT OR Apache-2.0) AND Zlib"),
        (
            ["GPL-3.0-or-later AND Apache-2.0", "Apache-2.0"],
            "GPL-3.0-or-later AND Apache-2.0",
        ),
        (
            ["GPL-2.0-only WITH Classpath-exception-2.0", "MIT"],
            "GPL-2.0-only WITH Classpath-exception-2.0 AND MIT",
        ),
        (
            ["(MIT OR Apache-2.0)", "Zlib OR BSD-2-Clause"],
            "(MIT OR Apache-2.0) AND (Zlib OR BSD-2-Clause)",
        ),
    ],
)
def test_combined_license_headers_keep_their_grouping(
    tmp_path: Path, headers: list[str], expected: str
) -> None:
    module = _generator_module()
    text = "".join(f"// SPDX-License-Identifier: {item}\n" for item in headers)
    assert module._spdx_expression(text) == expected
    directory = tmp_path / "dual"
    directory.mkdir()
    (directory / "LICENSE").write_text(text, encoding="utf-8")
    assert module._license_file_title(directory) == expected
    assert module._normalise_license(headers) == expected


@pytest.mark.parametrize("output_option", ["--sbom-out", "--out-dir"])
def test_recipe_sbom_uses_supported_inspect_output(
    tmp_path: Path, output_option: str
) -> None:
    tool = tmp_path / "eb-stack"
    tool.write_text(
        f"""#!{sys.executable}
import argparse
from pathlib import Path
import sys

assert sys.argv[1:3] == ["package", "inspect"]
parser = argparse.ArgumentParser()
parser.add_argument("--source", type=Path, required=True)
parser.add_argument({output_option!r}, type=Path, dest="output", required=True)
if {output_option!r} == "--out-dir":
    parser.add_argument("--toolchain", choices=["system"], required=True)
args = parser.parse_args(sys.argv[3:])
assert args.source.is_file()
destination = args.output
if {output_option!r} == "--out-dir":
    destination = destination / "package.sbom.cdx.json"
destination.write_text('{{"bomFormat":"CycloneDX"}}', encoding="utf-8")
""",
        encoding="utf-8",
    )
    tool.chmod(0o700)
    output = tmp_path / "recipe.cdx.json"
    digest = tmp_path / "recipe.sha256"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "gen_recipe_sbom.py"),
            "--eb-stack",
            str(tool),
            "--source",
            str(ROOT / "packaging/spack/packages/gpridge/package.py"),
            "--output",
            str(output),
            "--sha",
            str(digest),
        ],
        check=True,
    )
    assert json.loads(output.read_text(encoding="utf-8")) == {"bomFormat": "CycloneDX"}
    assert (
        digest.read_text(encoding="utf-8").strip()
        == hashlib.sha256(output.read_bytes()).hexdigest()
    )


def test_recipe_sbom_install_follows_do_install() -> None:
    build = (ROOT / "meson.build").read_text(encoding="utf-8")
    start = build.index("'gpridge-recipe-sbom'")
    block = build[start : start + 900]
    assert "install: get_option('do_install')" in block
    assert "install: true" not in block


def test_newsfragment_describes_the_sbom_outputs() -> None:
    fragments = [
        path.read_text(encoding="utf-8")
        for path in (ROOT / "docs" / "newsfragments").glob("*.md")
    ]
    matching = [text for text in fragments if "-Dsbom" in text]
    assert matching
    text = "\n".join(matching)
    for required in ("read_build_info", "share/gpridge/sbom", "gpridge/sbom"):
        assert required in text


def test_python_components_emit_nanobind_and_robin_map(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "resolve_nanobind", ROOT / "python" / "resolve_nanobind.py"
    )
    assert spec is not None and spec.loader is not None
    resolver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(resolver)
    resolved = resolver.resolve()

    source = _fake_source(tmp_path)
    build = tmp_path / "build"
    info = _write_info(build, [])
    py_manifest = build / "sbom-python-components.json"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "sbom_manifest.py"),
            "--python",
            str(py_manifest),
            resolved["version"],
            resolved["include"],
            resolved["robin"],
            resolved["source"],
            resolved["header_sha256"],
        ],
        check=True,
    )
    output = tmp_path / "out"
    output.mkdir()
    depfile = tmp_path / "sbom.d"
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
            "--depfile",
            str(depfile),
            "--python-components",
            str(py_manifest),
        ],
        check=True,
    )
    dep_text = depfile.read_text(encoding="utf-8")
    assert str(py_manifest) in dep_text
    assert str(Path(resolved["source"])) in dep_text
    cdx = json.loads((output / "gpridge.cdx.json").read_text())
    by_name = {item["name"]: item for item in cdx["components"]}
    assert {"nanobind", "robin-map"} <= by_name.keys()
    nb = by_name["nanobind"]
    assert nb["version"] == resolved["version"]
    assert nb["licenses"][0]["expression"] == "BSD-3-Clause"
    assert (
        nb["hashes"][0]["content"]
        == hashlib.sha256(Path(resolved["source"]).read_bytes()).hexdigest()
    )
    assert _properties(nb)["gpridge:header-sha256"] == resolved["header_sha256"]
    rm = by_name["robin-map"]
    assert rm.get("version") not in (None, "unknown", "NOASSERTION")
    assert rm["licenses"][0]["expression"] == "MIT"
    assert _properties(rm)["gpridge:header-only"] == "true"
    assert len(_properties(rm)["gpridge:header-sha256"]) == 64

    spdx = json.loads((output / "gpridge.spdx.json").read_text())
    assert {"nanobind", "robin-map"} <= {item["name"] for item in spdx["packages"]}
    spdx3 = json.loads((output / "gpridge.spdx3.json").read_text())
    assert {"nanobind", "robin-map"} <= {
        item["name"] for item in spdx3["@graph"] if "name" in item
    }

    sdist_out = tmp_path / "sdist-out"
    sdist_out.mkdir()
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
            str(sdist_out / "gpridge.cdx.json"),
            "--spdx",
            str(sdist_out / "gpridge.spdx.json"),
            "--spdx3",
            str(sdist_out / "gpridge.spdx3.json"),
            "--sha",
            str(sdist_out / "gpridge.sbom.sha256"),
            "--header",
            str(sdist_out / "gpr_sbom_digest.h"),
            "--python-components",
            str(py_manifest),
            "--source-distribution",
        ],
        check=True,
    )
    sdist_cdx = json.loads((sdist_out / "gpridge.cdx.json").read_text())
    sdist_by_name = {item["name"]: item for item in sdist_cdx["components"]}
    assert {"nanobind", "robin-map"} <= sdist_by_name.keys()
    assert "hashes" not in sdist_by_name["nanobind"]
    assert "gpridge:header-sha256" not in _properties(sdist_by_name["nanobind"])
    assert "gpridge:header-sha256" not in _properties(sdist_by_name["robin-map"])
