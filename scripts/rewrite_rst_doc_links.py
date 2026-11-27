#!/usr/bin/env python3
"""Turn exported `` `title <page.html>`_ `` links into Sphinx ``:doc:`` roles.

ox-rst writes a file link as an HTML filename so the published site
lands on the page. Linkcheck then looks for that .html file beside the
RST source, where only the .rst exists. A ``:doc:`` role names the same
page and is resolved by Sphinx.

A relative link to an .html page that has no RST source is reported and
fails the export: Sphinx would otherwise treat it as an external address
and the dead link would pass the -W build.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "source"
LINK = re.compile(r"`([^`]*?)\s<([^>\s]+)>`_", re.S)
# Trees published beside the Sphinx site, not pages of it.
SIBLING_TREES = ("api-cpp/",)
UNRESOLVED: list[tuple[Path, str]] = []


def _in_grid_row(text: str, start: int) -> bool:
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", start)
    if line_end < 0:
        line_end = len(text)
    line = text[line_start:line_end].lstrip()
    return line.startswith("|") or line.startswith("+")


def _doc_role(title: str, uri: str, rst: Path) -> str | None:
    if uri.startswith(("http://", "https://", "mailto:")):
        return None
    path, _hash, _fragment = uri.partition("#")
    if not path.endswith(".html"):
        return None
    target = (rst.parent / (path[:-5] + ".rst")).resolve()
    try:
        rel = target.relative_to(SOURCE.resolve())
    except ValueError:
        return None
    if not target.is_file():
        if not str(rel).startswith(SIBLING_TREES):
            UNRESOLVED.append((rst, uri))
        return None
    if _fragment:
        return None
    return f":doc:`{title} <{path[:-5]}>`"


def rewrite(text: str, rst: Path) -> str:
    def replace(match: re.Match[str]) -> str:
        title = " ".join(match.group(1).split())
        uri = match.group(2)
        role = _doc_role(title, uri, rst)
        if role is None:
            return match.group(0)
        if not _in_grid_row(text, match.start()):
            return role
        # A grid cell is padded with spaces. Keep this row the same width.
        gap = len(match.group(0)) - len(role)
        if gap < 0:
            return match.group(0)
        return role + (" " * gap)

    return LINK.sub(replace, text)


def main() -> int:
    changed = 0
    for rst in SOURCE.rglob("*.rst"):
        original = rst.read_text(encoding="utf-8")
        updated = rewrite(original, rst)
        if updated != original:
            rst.write_text(updated, encoding="utf-8")
            changed += 1
    print(f"rewrote doc links in {changed} rst files")
    for rst, uri in UNRESOLVED:
        print(
            f"error: {rst.relative_to(ROOT)} links to {uri}, but no page exists at that path (a page that is planned but not written yet also shows up here)"
        )
    return 1 if UNRESOLVED else 0


if __name__ == "__main__":
    raise SystemExit(main())
