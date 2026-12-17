"""Regression tests for scripts/check_version_sot.py."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_version_sot as cvs


def test_citation_cff_spec_version_is_allowed_for_cff_schema_version() -> None:
    citation = cvs.ROOT / "CITATION.cff"
    spec = ".".join(("1", "2", "0"))
    assert cvs.allowed_line(citation, f"cff-version: {spec}", spec)
    assert cvs.allowed_line(citation, f"version: {spec}", spec)
    assert not cvs.allowed_line(citation, f"title: gpridge {spec}", spec)
