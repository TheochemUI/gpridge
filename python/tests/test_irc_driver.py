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


@pytest.mark.parametrize(
    "version", [(1, 82), (2, 0), (2, 34), (2, 73), (2, 74), (2, 83), (3, 82), (3, 84)]
)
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

def _trace_well(evaluate, *, from_surface=False, max_steps=40):
    import numpy as np

    driver = load_driver()
    library = driver.load_lib(Path(driver.default_rgsaddle_library()))
    config = driver.IrcConfig(
        version=driver.stated_version(library),
        dx=0.15,
        force_tol=0.05,
        force_gate=2,
        max_inner=10,
        kind=driver.RGSADDLE_IRC_GS2,
    )
    return driver.roll(
        library,
        config,
        evaluate,
        2,
        np.zeros(6),
        np.ones(2),
        np.array([1.0, 0, 0, 0, 0, 0]),
        driver.RGSADDLE_IRC_FORWARD,
        max_steps,
        from_surface=from_surface,
    )


def test_driver_keeps_the_accepted_sample_without_replaying_the_oracle():
    driver = load_driver()
    calls = []

    def measured(position):
        calls.append(position.copy())
        return driver.analytic_well(position)

    point = _trace_well(measured, max_steps=1)
    assert point["calls"] == len(calls)
    assert point["outer_steps"] == 1
    assert not point["at_minimum"]
    assert len(calls) == point["inner_steps"] + 1
    expected = driver.analytic_well(point["positions"].ravel())
    assert point["energy"] == expected[0]
    assert point["fmax"] == abs(expected[1][0])


@pytest.mark.parametrize("from_surface", [False, True])
def test_driver_propagates_the_surface_exception(from_surface):
    error = ValueError("failed gradient")

    def broken(_position):
        raise error

    with pytest.raises(ValueError, match="failed gradient") as result:
        _trace_well(broken, from_surface=from_surface)
    assert result.value is error

