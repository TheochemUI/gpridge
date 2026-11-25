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
