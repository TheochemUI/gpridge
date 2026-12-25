# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The reaction-path benchmark drives the librgsaddle that gpridge loads."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_the_driver_follows_the_analytic_well():
    """Sessions open, both branches descend, and the refinement climbs."""
    path = ROOT / "bench" / "baselines" / "baker_irc_rg.py"
    spec = importlib.util.spec_from_file_location("baker_irc_rg", path)
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    library = driver.load_lib(Path(driver.default_rgsaddle_library()))
    assert driver.self_test(library) == 0
