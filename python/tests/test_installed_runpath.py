# Copyright (c) gpridge developers
"""Regression tests for multiarch build directory reuse in installed_runpath."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tests" / "cinstall" / "installed_runpath.py"


def _load():
    spec = importlib.util.spec_from_file_location("installed_runpath", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_meson_info(dest: Path, source: Path, *, error: bool = False) -> None:
    info_dir = dest / "meson-info"
    info_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "directories": {"source": str(source), "build": str(dest)},
        "error": error,
    }
    (info_dir / "meson-info.json").write_text(json.dumps(payload), encoding="utf-8")


def test_multiarch_build_dir_isolates_distinct_sources(tmp_path: Path, monkeypatch):
    module = _load()
    monkeypatch.setattr(module.tempfile, "gettempdir", lambda: str(tmp_path))
    src_a = tmp_path / "checkout-a"
    src_b = tmp_path / "checkout-b"
    src_a.mkdir()
    src_b.mkdir()
    dest_a = module.multiarch_build_dir(src_a)
    dest_b = module.multiarch_build_dir(src_b)
    assert dest_a != dest_b
    assert dest_a == module.multiarch_build_dir(src_a)


def test_can_reconfigure_rejects_mismatched_or_errored_builds(tmp_path: Path):
    module = _load()
    src_a = tmp_path / "src-a"
    src_b = tmp_path / "src-b"
    src_a.mkdir()
    src_b.mkdir()

    dest_ok = tmp_path / "ok"
    _write_meson_info(dest_ok, src_a, error=False)
    assert module.can_reconfigure(dest_ok, src_a)
    assert not module.can_reconfigure(dest_ok, src_b)

    dest_err = tmp_path / "err"
    _write_meson_info(dest_err, src_a, error=True)
    assert not module.can_reconfigure(dest_err, src_a)

    dest_bad = tmp_path / "bad"
    (dest_bad / "meson-info").mkdir(parents=True)
    (dest_bad / "meson-info" / "meson-info.json").write_text("{", encoding="utf-8")
    assert not module.can_reconfigure(dest_bad, src_a)


def test_ensure_multiarch_build_wipes_stale_dir_and_reconfigures_matching_dir(
    tmp_path: Path, monkeypatch
):
    module = _load()
    monkeypatch.setattr(module.tempfile, "gettempdir", lambda: str(tmp_path))
    src = tmp_path / "repo"
    stale_src = tmp_path / "deleted-repo"
    src.mkdir()

    dest = module.multiarch_build_dir(src)
    _write_meson_info(dest, stale_src, error=False)
    stale_marker = dest / "stale.txt"
    stale_marker.write_text("old", encoding="utf-8")

    recorded: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object):
        recorded.append(list(cmd))
        return None

    monkeypatch.setattr(module, "run", fake_run)

    got = module.ensure_multiarch_build("meson", src, None)
    assert got == dest
    assert not stale_marker.exists()
    assert "--reconfigure" not in recorded[0]

    _write_meson_info(dest, src, error=False)
    module.ensure_multiarch_build("meson", src, None)
    assert recorded[1][2] == "--reconfigure"
