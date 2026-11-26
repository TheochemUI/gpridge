# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The C++ GP-NEB how-to must match gpr_neb_search."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOWTO = ROOT / "docs" / "orgmode" / "howto" / "gpneb_cpp.org"


def test_gpneb_howto_matches_gpr_neb_search_modes():
    text = HOWTO.read_text(encoding="utf-8")
    assert "gpr_neb_search= refuses" not in text
    assert "multiple of 3" in text
    assert "GPR_NEB_GP_OIE" in text
    assert "GPR_NEB_GP_AIE" in text
    assert "GPR_NEB_GP_LOCAL" in text
    assert "GPR_ERR_INVALID_ARG" in text
