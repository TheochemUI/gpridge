"""Pixi lock coverage for the SBOM schema validator."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_pixi_python_environment_locks_modern_jsonschema() -> None:
    manifest = tomllib.loads((ROOT / "pixi.toml").read_text(encoding="utf-8"))
    requirement = manifest["feature"]["python"]["pypi-dependencies"]["jsonschema"]
    assert requirement == ">=4,<5"
    assert "cffconvert" not in manifest["feature"]["python"]["dependencies"]
    locked = (ROOT / "pixi.lock").read_text(encoding="utf-8")
    assert re.search(
        r"name: jsonschema\s+version: 4\.", locked, flags=re.MULTILINE
    )
