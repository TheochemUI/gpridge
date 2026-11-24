# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Fast policy checks for the isolated wheel metadata test."""

from __future__ import annotations

import tomllib
from pathlib import Path

from conftest import _entry_is_source_tree
from test_wheel_metadata import _module_path_is_permitted

ROOT = Path(__file__).resolve().parents[2]
WHEEL_TEST = "python/tests/test_wheel_metadata.py"


def test_root_conftest_identifies_the_source_package():
    assert _entry_is_source_tree(str(ROOT / "python"))
    assert not _entry_is_source_tree(str(ROOT / "subprojects"))


def test_wheel_build_prerequisites_allow_interpreter_prefixes_only():
    pixi_prefix = ROOT / ".pixi" / "envs" / "x"
    module_path = pixi_prefix / "lib" / "python3.12" / "site-packages" / "build.py"
    assert _module_path_is_permitted(module_path, (pixi_prefix,))
    assert not _module_path_is_permitted(ROOT / "python" / "build.py", (pixi_prefix,))


def test_existing_wheel_and_coverage_jobs_do_not_rebuild_the_wheel():
    pixi = tomllib.loads((ROOT / "pixi.toml").read_text())
    coverage = pixi["feature"]["python"]["tasks"]["test-coverage"]["cmd"]
    assert f"--ignore={WHEEL_TEST}" in coverage

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    cibuildwheel = pyproject["tool"]["cibuildwheel"]["test-command"]
    assert f"--ignore={{project}}/{WHEEL_TEST}" in cibuildwheel
