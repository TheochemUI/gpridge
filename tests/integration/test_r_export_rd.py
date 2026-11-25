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


def _split_top_level(text: str, separators: str) -> list[str]:
    """Split on separators that sit outside strings and brackets."""
    parts: list[str] = []
    depth = 0
    quote: str | None = None
    escaped = False
    current: list[str] = []
    for char in text:
        if quote is not None:
            current.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
            current.append(char)
            continue
        if char in "([{":
            depth += 1
            current.append(char)
            continue
        if char in ")]}":
            depth = max(0, depth - 1)
            current.append(char)
            continue
        if depth == 0 and char in separators:
            parts.append("".join(current))
            current = []
            continue
        current.append(char)
    parts.append("".join(current))
    return parts


def _balanced_from(text: str, open_at: int, open_char: str, close_char: str) -> int:
    """Index of the matching closer, or -1. ``open_at`` points at ``open_char``."""
    depth = 0
    quote: str | None = None
    escaped = False
    for index in range(open_at, len(text)):
        char = text[index]
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
            continue
        if char == open_char:
            depth += 1
        elif char == close_char:
            depth -= 1
            if depth == 0:
                return index
    return -1


def _r_source() -> str:
    return (PKG / "R" / "gpridge.R").read_text(encoding="utf-8")


def _function_span(source: str, name: str) -> tuple[int, int, int]:
    """Return (signature open paren, signature close paren, body end)."""
    match = re.search(
        rf"(?m)^{re.escape(name)}\s*<-\s*function\s*\(",
        source,
    )
    if match is None:
        raise AssertionError(f"{name}: R function not found")
    open_at = match.end() - 1
    close_at = _balanced_from(source, open_at, "(", ")")
    if close_at < 0:
        raise AssertionError(f"{name}: unclosed formals")
    cursor = close_at + 1
    while cursor < len(source) and source[cursor] in " \t\r\n":
        cursor += 1
    if cursor < len(source) and source[cursor] == "{":
        body_end = _balanced_from(source, cursor, "{", "}")
        if body_end < 0:
            raise AssertionError(f"{name}: unclosed body")
        return open_at, close_at, body_end
    # A one-line body runs until the statement is balanced and the line ends.
    body_end = cursor
    depth = 0
    quote: str | None = None
    escaped = False
    while body_end < len(source):
        char = source[body_end]
        if quote is not None:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            body_end += 1
            continue
        if char in "\"'":
            quote = char
            body_end += 1
            continue
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == "\n" and depth <= 0:
            break
        body_end += 1
    return open_at, close_at, body_end


def _formals(name: str, source: str | None = None) -> list[str]:
    source = _r_source() if source is None else source
    open_at, close_at, _body_end = _function_span(source, name)
    raw = source[open_at + 1 : close_at]
    names: list[str] = []
    for part in _split_top_level(raw, ","):
        piece = part.strip()
        if not piece:
            continue
        names.append(_split_top_level(piece, "=")[0].strip())
    return names


def _argument_names(text: str) -> list[str]:
    section = _section(text, "arguments")
    names: list[str] = []
    for raw in re.findall(r"\\item\{([^{}]*)\}", section):
        for part in raw.split(","):
            name = part.strip()
            if name:
                names.append(name)
    return names


def _last_statement(body: str) -> str:
    pieces = _split_top_level(body, ";\n")
    kept: list[str] = []
    for piece in pieces:
        lines = []
        for line in piece.splitlines():
            quote: str | None = None
            escaped = False
            cut = len(line)
            for index, char in enumerate(line):
                if quote is not None:
                    if escaped:
                        escaped = False
                    elif char == "\\":
                        escaped = True
                    elif char == quote:
                        quote = None
                    continue
                if char in "\"'":
                    quote = char
                elif char == "#":
                    cut = index
                    break
            stripped = line[:cut].strip()
            if stripped:
                lines.append(stripped)
        statement = " ".join(lines).strip()
        if statement:
            kept.append(statement)
    return kept[-1] if kept else ""


def _returns_value(name: str, source: str | None = None) -> bool:
    """A trailing ``invisible(NULL)`` is a side effect. Anything else is a value."""
    source = _r_source() if source is None else source
    open_at, close_at, body_end = _function_span(source, name)
    cursor = close_at + 1
    while cursor < len(source) and source[cursor] in " \t\r\n":
        cursor += 1
    body = source[cursor : body_end + 1]
    if body.startswith("{") and body.endswith("}"):
        body = body[1:-1]
    last = _last_statement(body)
    return re.fullmatch(r"invisible\s*\(\s*NULL\s*\)", last) is None


def test_exported_rd_arguments_match_formals_and_values():
    topics = _rd_text()
    source = _r_source()
    problems: list[str] = []
    for name in _exports():
        text = topics.get(name)
        if text is None:
            continue
        documented = _argument_names(text)
        expected = _formals(name, source)
        if documented != expected:
            problems.append(
                f"{name}: arguments {documented} != formals {expected}"
            )
        if _returns_value(name, source) and not _section(text, "value").strip():
            problems.append(f"{name}: value")
    assert not problems, "\n".join(problems)
