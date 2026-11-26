# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Unit tests for gpr_optim.build_info covering every branch and fallback."""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

import gpr_optim
from gpr_optim import _core, build_info


def _write_sbom_set(directory: Path, cyclonedx: dict[str, Any]) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    raw_cdx = json.dumps(cyclonedx, sort_keys=True).encode("utf-8")
    (directory / "gpridge.cdx.json").write_bytes(raw_cdx)
    (directory / "gpridge.spdx.json").write_text('{"spdxVersion":"SPDX-2.3"}')
    (directory / "gpridge.spdx3.json").write_text('{"@graph":[]}')
    return hashlib.sha256(raw_cdx).hexdigest()


def test_core_build_info_reads_extension_and_handles_invalid_modules(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = build_info._core_build_info()
    assert isinstance(real, dict)
    assert set(real.keys()) >= {"version", "sbom_sha256", "source_date_epoch"}
    assert real == {k: str(v) for k, v in _core.build_info().items()}

    monkeypatch.setitem(sys.modules, "gpr_optim._core", None)
    monkeypatch.delattr(gpr_optim, "_core", raising=False)
    assert build_info._core_build_info() is None

    non_callable = types.SimpleNamespace(build_info="not-callable")
    monkeypatch.setitem(sys.modules, "gpr_optim._core", non_callable)
    monkeypatch.setattr(gpr_optim, "_core", non_callable, raising=False)
    assert build_info._core_build_info() is None

    non_dict = types.SimpleNamespace(build_info=lambda: ["not", "a", "dict"])
    monkeypatch.setitem(sys.modules, "gpr_optim._core", non_dict)
    monkeypatch.setattr(gpr_optim, "_core", non_dict, raising=False)
    assert build_info._core_build_info() is None

    with_none = types.SimpleNamespace(build_info=lambda: {"version": "1.2.3", 7: None})
    monkeypatch.setitem(sys.modules, "gpr_optim._core", with_none)
    monkeypatch.setattr(gpr_optim, "_core", with_none, raising=False)
    assert build_info._core_build_info() == {"version": "1.2.3", "7": ""}


def test_runtime_components_reads_registry_and_handles_fallbacks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = build_info._runtime_components()
    assert isinstance(real, list)

    monkeypatch.setitem(sys.modules, "gpr_optim.provenance", None)
    monkeypatch.delattr(gpr_optim, "provenance", raising=False)
    assert build_info._runtime_components() is None

    invalid_reg = types.SimpleNamespace(
        component_registry=lambda: {"components": "invalid"}
    )
    monkeypatch.setitem(sys.modules, "gpr_optim.provenance", invalid_reg)
    monkeypatch.setattr(gpr_optim, "provenance", invalid_reg, raising=False)
    assert build_info._runtime_components() == []

    mixed_reg = types.SimpleNamespace(
        component_registry=lambda: {"components": [{"name": "eigen"}, "bad"]}
    )
    monkeypatch.setitem(sys.modules, "gpr_optim.provenance", mixed_reg)
    monkeypatch.setattr(gpr_optim, "provenance", mixed_reg, raising=False)
    assert build_info._runtime_components() == [{"name": "eigen"}]


def test_same_directory_falls_back_on_oserror(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert build_info._same_directory(tmp_path / "a" / "..", tmp_path) is True
    assert build_info._same_directory(tmp_path / "a", tmp_path / "b") is False

    def broken_resolve(self: Path) -> Path:
        raise OSError("resolve failed")

    monkeypatch.setattr(Path, "resolve", broken_resolve)
    assert build_info._same_directory(tmp_path / "a" / "..", tmp_path) is True
    assert build_info._same_directory(tmp_path / "a", tmp_path / "b") is False


def test_dependencies_from_cyclonedx_parses_all_license_and_hash_forms() -> None:
    assert build_info._dependencies_from_cyclonedx({"components": "invalid"}) == {}

    document = {
        "components": [
            "not-a-dict",
            {"name": "missing-purl"},
            {"name": "empty-purl", "purl": ""},
            {
                "name": "expr-comp",
                "version": "1.0",
                "purl": "pkg:generic/expr-comp@1.0",
                "licenses": [{"expression": "BSD-3-Clause"}],
                "hashes": [
                    {"alg": "SHA-256", "content": "abc123"},
                    {"alg": "SHA-256"},
                    "bad-hash",
                ],
            },
            {
                "name": "id-comp",
                "version": "2.0",
                "purl": "pkg:generic/id-comp@2.0",
                "licenses": [{"license": {"id": "MIT"}}],
            },
            {
                "name": "named-comp",
                "version": "3.0",
                "purl": "pkg:generic/named-comp@3.0",
                "licenses": [{"license": {"name": "Custom-1.0"}}],
            },
            {
                "name": "empty-lic",
                "version": "4.0",
                "purl": "pkg:generic/empty-lic@4.0",
                "licenses": [{"license": {}}],
            },
            {
                "name": "str-lic",
                "version": "5.0",
                "purl": "pkg:generic/str-lic@5.0",
                "licenses": ["not-a-dict"],
            },
            {
                "name": "other-lic",
                "version": "6.0",
                "purl": "pkg:generic/other-lic@6.0",
                "licenses": [{"other": "x"}],
            },
        ]
    }
    deps = build_info._dependencies_from_cyclonedx(document)
    assert deps["pkg:generic/expr-comp@1.0"] == {
        "name": "expr-comp",
        "version": "1.0",
        "license": "BSD-3-Clause",
        "hashes": [{"alg": "SHA-256", "content": "abc123"}],
    }
    assert deps["pkg:generic/id-comp@2.0"]["license"] == "MIT"
    assert deps["pkg:generic/named-comp@3.0"]["license"] == "Custom-1.0"
    assert deps["pkg:generic/empty-lic@4.0"]["license"] == ""
    assert deps["pkg:generic/str-lic@5.0"]["license"] == ""
    assert deps["pkg:generic/other-lic@6.0"]["license"] == ""


def test_sbom_directories_deduplicates_and_handles_base_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    override = tmp_path / "prefix" / "share" / "gpridge" / "sbom"
    monkeypatch.setenv("GPRIDGE_SBOM_DIR", str(override))
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "prefix"))
    module_file = tmp_path / "prefix" / "lib" / "gpr_optim" / "build_info.py"
    dirs = build_info.sbom_directories(module_file)
    assert dirs[0] == override
    assert dirs.count(override) == 1
    assert dirs[1] == module_file.resolve().parent / "sbom"
    assert tmp_path / "prefix" / "share" / "gpridge" / "sbom" in dirs

    monkeypatch.delenv("GPRIDGE_SBOM_DIR", raising=False)
    monkeypatch.setattr(sys, "base_prefix", "")
    dirs_root = build_info.sbom_directories(Path("/"))
    assert Path(sys.prefix) / "share" / "gpridge" / "sbom" in dirs_root


def test_read_build_info_disabled_verified_and_unverified_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(build_info, "_runtime_components", lambda: [{"name": "eigen"}])
    monkeypatch.setattr(
        build_info,
        "_core_build_info",
        lambda: {"version": "1.2.3", "sbom_sha256": "", "source_date_epoch": "99"},
    )
    disabled = build_info.read_build_info()
    assert disabled == {
        "version": "1.2.3",
        "sbom_sha256": "",
        "source_date_epoch": "99",
        "dependencies": {},
        "source": "sbom-disabled",
        "digest_verified": False,
        "runtime_components": [{"name": "eigen"}],
    }

    sbom_dir = tmp_path / "sbom"
    digest = _write_sbom_set(
        sbom_dir,
        {
            "bomFormat": "CycloneDX",
            "metadata": {"component": {"version": "0.7.1"}},
            "components": [
                {
                    "name": "eigen",
                    "version": "3.4.0",
                    "purl": "pkg:generic/eigen@3.4.0",
                }
            ],
        },
    )
    monkeypatch.delenv("GPRIDGE_SBOM_DIR", raising=False)
    monkeypatch.setattr(build_info, "sbom_directories", lambda *_a, **_k: [sbom_dir])

    monkeypatch.setattr(
        build_info,
        "_core_build_info",
        lambda: {"version": "", "sbom_sha256": digest, "source_date_epoch": "100"},
    )
    verified = build_info.read_build_info()
    assert verified["version"] == "0.7.1"
    assert verified["sbom_sha256"] == digest
    assert verified["digest_verified"] is True
    assert "pkg:generic/eigen@3.4.0" in verified["dependencies"]

    monkeypatch.setattr(
        build_info,
        "_core_build_info",
        lambda: {"version": "0.7.9", "sbom_sha256": digest, "source_date_epoch": "100"},
    )
    verified_with_core_version = build_info.read_build_info()
    assert verified_with_core_version["version"] == "0.7.9"

    monkeypatch.setattr(build_info, "_core_build_info", lambda: None)
    unverified = build_info.read_build_info()
    assert unverified["digest_verified"] is False
    assert unverified["version"] == "0.7.1"

    non_dict_dir = tmp_path / "non-dict"
    non_dict_dir.mkdir()
    (non_dict_dir / "gpridge.cdx.json").write_text("[]", encoding="utf-8")
    (non_dict_dir / "gpridge.spdx.json").write_text('{"spdxVersion":"SPDX-2.3"}')
    (non_dict_dir / "gpridge.spdx3.json").write_text('{"@graph":[]}')
    monkeypatch.setattr(
        build_info, "sbom_directories", lambda *_a, **_k: [non_dict_dir]
    )
    non_dict_info = build_info.read_build_info()
    assert non_dict_info["dependencies"] == {}
    assert non_dict_info["version"] == ""

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setattr(build_info, "sbom_directories", lambda *_a, **_k: [empty_dir])
    with pytest.raises(build_info.SbomLookupError, match="not importable"):
        build_info.read_build_info()


def test_select_documents_stale_override_and_mismatch_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stale = tmp_path / "stale"
    good = tmp_path / "good"
    _write_sbom_set(
        stale, {"bomFormat": "CycloneDX", "components": [{"name": "stale"}]}
    )
    good_digest = _write_sbom_set(
        good, {"bomFormat": "CycloneDX", "components": [{"name": "good"}]}
    )

    monkeypatch.delenv("GPRIDGE_SBOM_DIR", raising=False)
    monkeypatch.setattr(build_info, "sbom_directories", lambda *_a, **_k: [stale])
    with pytest.raises(build_info.SbomLookupError, match="does not match"):
        build_info._select_documents(good_digest)

    monkeypatch.setenv("GPRIDGE_SBOM_DIR", str(stale))
    monkeypatch.setattr(build_info, "sbom_directories", lambda *_a, **_k: [stale, good])
    docs, found_digest = build_info._select_documents(good_digest)
    assert docs is not None
    assert found_digest == good_digest

    monkeypatch.setattr(build_info, "sbom_directories", lambda *_a, **_k: [stale])
    with pytest.raises(build_info.SbomLookupError, match="GPRIDGE_SBOM_DIR="):
        build_info._select_documents(good_digest)

    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(build_info, "sbom_directories", lambda *_a, **_k: [empty])
    with pytest.raises(build_info.SbomLookupError, match="no complete installed SBOM"):
        build_info._select_documents(good_digest)
