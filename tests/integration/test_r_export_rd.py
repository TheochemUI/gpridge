# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Every name exported by the R package has an Rd topic."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "r" / "gpridge"


def _exports() -> list[str]:
    text = (PKG / "NAMESPACE").read_text(encoding="utf-8")
    return re.findall(r"^export\(([^)]+)\)", text, re.M)


def _rd_text() -> dict[str, str]:
    topics: dict[str, str] = {}
    for path in sorted((PKG / "man").glob("*.Rd")):
        text = path.read_text(encoding="utf-8")
        for alias in re.findall(r"\\alias\{([^}]+)\}", text):
            topics[alias] = text
    return topics


def _section(text: str, name: str) -> str:
    marker = "\\" + name + "{"
    start = text.find(marker)
    if start < 0:
        return ""
    open_at = start + len(marker) - 1
    depth = 0
    for index in range(open_at, len(text)):
        char = text[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[open_at + 1 : index]
    return ""


def test_every_export_has_an_rd_topic():
    topics = _rd_text()
    missing = [name for name in _exports() if name not in topics]
    assert missing == []


def test_exported_rd_topics_name_usage_title_and_description():
    topics = _rd_text()
    bare: list[str] = []
    for name in _exports():
        text = topics.get(name)
        if text is None:
            continue
        if not _section(text, "title").strip():
            bare.append(f"{name}: title")
        if not _section(text, "description").strip():
            bare.append(f"{name}: description")
        usage = _section(text, "usage")
        if f"{name}(" not in usage:
            bare.append(f"{name}: usage")
    assert bare == []
