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


def test_formal_lake_manifest_and_mpmath_comment_are_ignored() -> None:
    ver = ".".join(("1", "3", "0"))
    texts = {
        cvs.ROOT / "formal/lean/lake-manifest.json": f'{{"version": "{ver}",\n',
        cvs.ROOT
        / "tests/gpr/bo/BayesianQuadratureKernelTest.cpp": f"// mpmath {ver}, 100 digits\n",
        cvs.ROOT / "tests/gpr/ExampleTest.cpp": f"// gpridge {ver}\n",
    }
    hits = cvs.stray_copies(texts, ver)
    assert len(hits) == 1
    assert hits[0].startswith("tests/gpr/ExampleTest.cpp:1:")
