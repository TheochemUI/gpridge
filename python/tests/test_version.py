# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""gpr_optim.__version__ and its fallbacks."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import pytest

import gpr_optim
from gpr_optim import _version

ROOT = Path(__file__).resolve().parents[2]
_VERSION_LINE = re.compile(
    r"^[ \t]*version: '([0-9]+\.[0-9]+\.[0-9]+)',[ \t]*$", re.MULTILINE
)


def _meson_version() -> str:
    found = _VERSION_LINE.findall((ROOT / "meson.build").read_text(encoding="utf-8"))
    assert len(found) == 1
    return found[0]


def _installed_version() -> str:
    """Version meson-python records from the project table."""
    try:
        return metadata.version("gpr_optim")
    except metadata.PackageNotFoundError as exc:
        imported = Path(getattr(gpr_optim, "__file__", "")).resolve()
        source = (ROOT / "python" / "gpr_optim" / "__init__.py").resolve()
        where = f"gpr_optim was imported from {imported}."
        if imported == source:
            where += (
                " That is the source tree, which has no dist-info, so pytest "
                "imported the checkout instead of an installed package."
            )
        pytest.fail(
            f"importlib.metadata found no gpr_optim distribution ({exc}). {where}"
        )


def test_version_matches_meson_and_the_installed_metadata():
    import tomllib

    version = _meson_version()
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    assert project.get("dynamic") == ["version"]
    assert "version" not in project
    assert gpr_optim.__version__ == version
    assert _installed_version() == version
    assert "__version__" in gpr_optim.__all__


def test_without_core_the_metadata_version_is_used(monkeypatch):
    try:
        installed = metadata.version("gpr_optim")
    except metadata.PackageNotFoundError:
        pytest.skip("gpr_optim is not installed")

    def no_core(name):
        raise ImportError(name)

    monkeypatch.setattr(_version.importlib, "import_module", no_core)
    assert _version.resolve_version() == installed


def test_without_core_or_metadata_the_version_is_unknown(monkeypatch):
    def no_core(name):
        raise ImportError(name)

    def no_metadata(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(_version.importlib, "import_module", no_core)
    monkeypatch.setattr(_version.metadata, "version", no_metadata)
    assert _version.resolve_version() == _version.UNKNOWN


def test_the_build_directory_is_on_the_path_before_the_version_is_read(tmp_path):
    import gpr_optim._core as core

    package = tmp_path / "src" / "gpr_optim"
    shutil.copytree(
        Path(gpr_optim.__file__).parent,
        package,
        ignore=shutil.ignore_patterns("*.so", "__pycache__"),
    )
    build = tmp_path / "build"
    build.mkdir()
    shutil.copy(core.__file__, build)
    probe = (
        "import importlib.metadata as m\n"
        "def gone(name):\n"
        "    raise m.PackageNotFoundError(name)\n"
        "m.version = gone\n"
        "import gpr_optim\n"
        "print(gpr_optim.__version__)\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(tmp_path / "src")
    env["GPR_PYTHON_BUILD_DIR"] = str(build)
    done = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert done.stdout.strip() == core.__version__
