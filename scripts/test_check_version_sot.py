"""Regression tests for scripts/check_version_sot.py."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_version_sot as cvs


def test_citation_cff_spec_version_is_allowed_for_1_2_0() -> None:
    citation = cvs.ROOT / "CITATION.cff"
    assert cvs.allowed_line(citation, "cff-version: 1.2.0", "1.2.0")
    assert cvs.allowed_line(citation, "version: 1.2.0", "1.2.0")
    assert not cvs.allowed_line(citation, "title: gpridge 1.2.0", "1.2.0")
