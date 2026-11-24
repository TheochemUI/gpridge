# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Fast policy checks for the isolated wheel metadata test."""

from __future__ import annotations

import importlib.util
import tomllib
from pathlib import Path

import pytest

from test_wheel_metadata import _module_path_is_permitted

ROOT = Path(__file__).resolve().parents[2]
WHEEL_TEST = "python/tests/test_wheel_metadata.py"


def test_root_conftest_identifies_the_source_package():
    spec = importlib.util.spec_from_file_location(
        "root_conftest_policy", ROOT / "conftest.py"
    )
    assert spec is not None
    assert spec.loader is not None
    root_conftest = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(root_conftest)
    assert root_conftest._entry_is_source_tree(str(ROOT / "python"))
    assert not root_conftest._entry_is_source_tree(str(ROOT / "subprojects"))


@pytest.mark.parametrize("environment", (".pixi/envs/x", ".venv"))
def test_wheel_build_prerequisites_allow_interpreter_prefixes_only(environment):
    prefix = ROOT / environment
    module_path = prefix / "lib" / "python3.12" / "site-packages" / "build.py"
    assert _module_path_is_permitted(module_path, (prefix,))
    assert not _module_path_is_permitted(ROOT / "python" / "build.py", (prefix,))


def test_wheel_metadata_ci_uses_a_built_wheel_once():
    workflow = (ROOT / ".github" / "workflows" / "c-cpp.yml").read_text()
    assert workflow.count("pytest python/tests/test_wheel_metadata.py") == 1
    assert "Check wheel metadata from built wheel" in workflow
    assert "python -m build --wheel --no-isolation --outdir wheelhouse" in workflow
    assert "pip install --force-reinstall --no-deps wheelhouse/*.whl" in workflow


def test_existing_wheel_jobs_do_not_rebuild_the_wheel():
    pixi = tomllib.loads((ROOT / "pixi.toml").read_text())
    coverage = pixi["feature"]["python"]["tasks"]["test-coverage"]["cmd"]
    assert f"--ignore={WHEEL_TEST}" in coverage

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    cibuildwheel = pyproject["tool"]["cibuildwheel"]["test-command"]
    assert f"--ignore={{project}}/{WHEEL_TEST}" in cibuildwheel


def test_wheel_build_prerequisites_are_test_dependencies():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    test_dependencies = pyproject["project"]["optional-dependencies"]["test"]
    for dependency in ("build", "meson", "meson-python", "nanobind", "ninja"):
        assert any(
            requirement == dependency
            or requirement.startswith((f"{dependency}=", f"{dependency}>"))
            for requirement in test_dependencies
        )
