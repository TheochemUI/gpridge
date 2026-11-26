"""Pixi lock coverage for the SBOM schema validator."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_pixi_python_environment_locks_modern_jsonschema() -> None:
    manifest = tomllib.loads((ROOT / "pixi.toml").read_text(encoding="utf-8"))
    requirement = manifest["feature"]["python"]["pypi-dependencies"]["jsonschema"]
    assert requirement == ">=4,<5"
    assert "cffconvert" not in manifest["feature"]["python"]["dependencies"]
    locked = (ROOT / "pixi.lock").read_text(encoding="utf-8")
    assert re.search(r"name: jsonschema\s+version: 4\.", locked, flags=re.MULTILINE)


def test_pixi_python_environment_locks_python_build_dependencies() -> None:
    lock = yaml.safe_load((ROOT / "pixi.lock").read_text(encoding="utf-8"))
    packages = lock["environments"]["python"]["packages"]["linux-build"]
    filenames = [
        entry.get("conda", entry.get("pypi", "")).rsplit("/", 1)[-1]
        for entry in packages
    ]
    assert any(name.startswith("importlib-metadata-") for name in filenames)
    assert any(name.startswith("zipp-") for name in filenames)


def test_every_configuring_environment_locks_license_expression() -> None:
    manifest = tomllib.loads((ROOT / "pixi.toml").read_text(encoding="utf-8"))
    assert manifest["dependencies"]["license-expression"] == ">=30,<31"
    lock = yaml.safe_load((ROOT / "pixi.lock").read_text(encoding="utf-8"))
    for name in ("default", "python"):
        packages = lock["environments"][name]["packages"]["linux-build"]
        filenames = [
            entry.get("conda", entry.get("pypi", "")).rsplit("/", 1)[-1]
            for entry in packages
        ]
        assert any(item.startswith("license-expression-30.") for item in filenames)


def _locked_filenames(lock: dict, environment: str) -> list[str]:
    packages = lock["environments"][environment]["packages"]["linux-build"]
    return [
        entry.get("conda", entry.get("pypi", "")).rsplit("/", 1)[-1]
        for entry in packages
    ]


def _locks_pytest(filenames: list[str]) -> bool:
    return any(re.match(r"pytest-\d", name) for name in filenames)


def _feature_depends_on_pytest(feature: dict) -> bool:
    return any(
        "pytest" in feature.get(section, {})
        for section in ("dependencies", "pypi-dependencies")
    )


def test_default_environment_does_not_lock_pytest() -> None:
    """Meson in the default environment must not be able to import pytest.

    rgpot registers ipi_driver_ase when that import works. ASE is not in
    the default environment, and the test then exits 5. pytest stays in
    the environments whose features declare it.
    """
    manifest = tomllib.loads((ROOT / "pixi.toml").read_text(encoding="utf-8"))
    assert "pytest" not in manifest["dependencies"]
    default = manifest["environments"]["default"]
    for feature_name in default["features"]:
        assert not _feature_depends_on_pytest(manifest["feature"][feature_name])
    lock = yaml.safe_load((ROOT / "pixi.lock").read_text(encoding="utf-8"))
    assert not _locks_pytest(_locked_filenames(lock, "default"))
    test_environments = [
        name
        for name, environment in manifest["environments"].items()
        if any(
            _feature_depends_on_pytest(manifest["feature"][feature_name])
            for feature_name in environment.get("features", [])
        )
    ]
    assert sorted(test_environments) == ["petmad-assets", "python", "symbolic"]
    for name in test_environments:
        assert _locks_pytest(_locked_filenames(lock, name)), name


def test_default_environment_locks_every_meson_sbom_test_module() -> None:
    tests_meson = (ROOT / "tests" / "meson.build").read_text(encoding="utf-8")
    listed = re.search(r"_sbom_modules = \[([^\]]*)\]", tests_meson)
    assert listed is not None
    modules = re.findall(r"'([^']+)'", listed.group(1))
    assert modules
    lock = yaml.safe_load((ROOT / "pixi.lock").read_text(encoding="utf-8"))
    packages = lock["environments"]["default"]["packages"]["linux-build"]
    filenames = [
        entry.get("conda", entry.get("pypi", "")).rsplit("/", 1)[-1]
        for entry in packages
    ]
    for module in modules:
        names = {module.replace("_", "-") + "-", module + "-"}
        assert any(item.startswith(tuple(names)) for item in filenames), module


def test_every_locked_python_meets_requires_python() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    floor = re.fullmatch(r">=(\d+)\.(\d+)", pyproject["project"]["requires-python"])
    assert floor is not None
    minimum = (int(floor.group(1)), int(floor.group(2)))
    lock = yaml.safe_load((ROOT / "pixi.lock").read_text(encoding="utf-8"))
    checked = 0
    for name, environment in lock["environments"].items():
        for entry in environment["packages"].get("linux-build", []):
            filename = entry.get("conda", "").rsplit("/", 1)[-1]
            version = re.match(r"python-(\d+)\.(\d+)\.", filename)
            if version is None:
                continue
            checked += 1
            found = (int(version.group(1)), int(version.group(2)))
            assert found >= minimum, (name, filename)
    assert checked


def test_pixi_python_environment_locks_spdx_tools() -> None:
    manifest = tomllib.loads((ROOT / "pixi.toml").read_text(encoding="utf-8"))
    requirement = manifest["feature"]["python"]["pypi-dependencies"]["spdx-tools"]
    assert requirement == ">=0.8,<0.9"
    lock = yaml.safe_load((ROOT / "pixi.lock").read_text(encoding="utf-8"))
    packages = lock["environments"]["python"]["packages"]["linux-build"]
    filenames = [entry.get("pypi", "").rsplit("/", 1)[-1] for entry in packages]
    assert any(name.startswith("spdx_tools-0.8.") for name in filenames)
