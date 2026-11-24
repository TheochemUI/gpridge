# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Fast policy checks for the isolated wheel metadata test."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WHEEL_TEST = "python/tests/test_wheel_metadata.py"


def test_root_conftest_describes_import_and_metadata_consistency():
    docstring = ast.get_docstring(ast.parse((ROOT / "conftest.py").read_text()))
    assert docstring is not None
    assert "searches all of ``sys.path``" in docstring
    assert "PackageNotFoundError even though" not in docstring


def test_existing_wheel_and_coverage_jobs_do_not_rebuild_the_wheel():
    pixi = tomllib.loads((ROOT / "pixi.toml").read_text())
    coverage = pixi["feature"]["python"]["tasks"]["test-coverage"]["cmd"]
    assert f"--ignore={WHEEL_TEST}" in coverage

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    cibuildwheel = pyproject["tool"]["cibuildwheel"]["test-command"]
    assert f"--ignore={{project}}/{WHEEL_TEST}" in cibuildwheel
