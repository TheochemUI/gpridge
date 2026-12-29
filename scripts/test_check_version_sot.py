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


def test_petmad_manifest_model_version_is_not_a_project_copy() -> None:
    ver = ".".join(("1", "5", "0"))
    allowed = f'    "version": "{ver}",'
    flagged = f'    "gpridge": "{ver}",'
    texts = {
        cvs.ROOT / "bench_data/petmad/manifest.json": allowed + "\n" + flagged + "\n",
        cvs.ROOT / "bench_data/other/manifest.json": allowed + "\n",
    }
    hits = cvs.stray_copies(texts, ver)
    assert hits == [
        f"bench_data/other/manifest.json:1: {allowed.strip()}",
        f"bench_data/petmad/manifest.json:2: {flagged.strip()}",
    ]


def test_kernel_tuner_version_in_prose_is_not_a_project_copy() -> None:
    ver = ".".join(("1", "6", "0"))
    texts = {
        cvs.ROOT / "docs/orgmode/howto/gpu.org": (
            f"and Kernel Tuner {ver}. Prefer the native modules.\n"
            f"and gpridge {ver}. Prefer the native modules.\n"
        ),
    }
    hits = cvs.stray_copies(texts, ver)
    assert len(hits) == 1
    assert hits[0].startswith("docs/orgmode/howto/gpu.org:2:")


def test_external_dependency_versions_matching_release_are_allowed() -> None:
    ver = ".".join(("2", "1", "0"))
    texts = {
        cvs.ROOT / "CHANGELOG.md": (
            f"- Bump `rgsaddle` to `v{ver}` (`c6a9f097`).\n"
            f"- Mention gpridge `v{ver}` in prose.\n"
        ),
        cvs.ROOT / "docs/orgmode/howto/ase_eon.org": (
            f"That script needs =pycapnp= {ver}, =tomli= and =rich=.\n"
            f"That script needs =gpridge= {ver}.\n"
        ),
        cvs.ROOT / "gpr/linalg/ScalapackLib.h": (
            f"// conda-forge scalapack {ver} bundles BLACS.\n"
            f"// gpridge {ver} fallback.\n"
        ),
        cvs.ROOT / "scripts/patches/doxyrest/doxyrest.py": (
            f'is_sphinx_tab_aware = sphinx_version >= version.parse("{ver}")\n'
            f'gpridge_version = "{ver}"\n'
        ),
    }
    hits = cvs.stray_copies(texts, ver)
    assert [hit.rsplit(": ", 1)[0] for hit in hits] == [
        "CHANGELOG.md:2",
        "docs/orgmode/howto/ase_eon.org:2",
        "gpr/linalg/ScalapackLib.h:2",
        "scripts/patches/doxyrest/doxyrest.py:2",
    ]
