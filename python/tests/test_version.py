# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""gpr_optim.__version__ and its fallbacks."""

from __future__ import annotations

import re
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
        return metadata.version("gpridge")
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
            f"importlib.metadata found no gpridge distribution ({exc}). {where}"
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
        installed = metadata.version("gpridge")
    except metadata.PackageNotFoundError:
        pytest.skip("the gpridge distribution is not installed")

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
