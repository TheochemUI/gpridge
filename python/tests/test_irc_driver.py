# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The reaction-path benchmark drives the librgsaddle that gpridge loads."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
DRIVER = ROOT / "bench" / "baselines" / "baker_irc_rg.py"


def test_help_without_site_packages(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(DRIVER), "--help"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--lib" in result.stdout


def load_driver():
    spec = importlib.util.spec_from_file_location("baker_irc_rg", DRIVER)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    return driver


@pytest.mark.parametrize("version", [(1, 82), (2, 0), (2, 34), (2, 73), (3, 82)])
def test_driver_rejects_incompatible_configs(version):
    driver = load_driver()
    library = SimpleNamespace(
        rgsaddle_abi_version=lambda: version[0] << 16 | version[1]
    )
    with pytest.raises(RuntimeError, match="rgsaddle ABI"):
        driver.stated_version(library)


def test_the_driver_follows_the_analytic_well():
    """Sessions open, both branches descend, and the refinement climbs."""
    driver = load_driver()
    library = driver.load_lib(Path(driver.default_rgsaddle_library()))
    version = driver.stated_version(library)
    assert (version.major, version.minor) == (2, 74)
    assert driver.self_test(library) == 0
