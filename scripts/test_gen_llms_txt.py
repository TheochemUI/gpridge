#!/usr/bin/env python3
"""A URL quoted in another page is not that page's own header."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "gen_llms_txt.py"
BASE = "https://theochemui.github.io/gpridge/"
MISSING = f"{BASE}missing.html"
OTHER = f"{BASE}other.html"


def _load():
    docutils = types.ModuleType("docutils")
    nodes = types.ModuleType("docutils.nodes")
    docutils.nodes = nodes
    sys.modules.setdefault("docutils", docutils)
    sys.modules.setdefault("docutils.nodes", nodes)
    spec = importlib.util.spec_from_file_location("gen_llms_txt_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_url_only_mentioned_in_another_page_body_is_missing(tmp_path: Path) -> None:
    module = _load()
    llms = "\n".join(
        [
            "# GPRidge",
            "> A summary.",
            "",
            "## Getting started",
            f"- [Other]({OTHER}): the page that quotes the missing URL",
            f"- [Missing]({MISSING}): not given its own header",
            "",
        ]
    )
    full = "\n".join(
        [
            "# GPRidge",
            "",
            "# Other",
            "",
            f"URL: {OTHER}",
            "",
            f"See {MISSING} for the page that was left out.",
            "",
        ]
    )
    (tmp_path / "llms.txt").write_text(llms, encoding="utf-8")
    (tmp_path / "llms-full.txt").write_text(full, encoding="utf-8")

    errors = module.validate_outputs(tmp_path, BASE)
    header = f"URL: {MISSING}"
    assert any(header in error for error in errors), errors
    assert all(f"URL: {OTHER}" not in error for error in errors), errors


def main() -> None:
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        test_url_only_mentioned_in_another_page_body_is_missing(Path(directory))


if __name__ == "__main__":
    main()
