#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Copy nanobind binding docstrings from ``_core.cpp`` into ``_core.pyi``.

The docstring is the string argument of ``.def`` / ``.def_prop_*``. Dict-key
literals inside the callback are not part of it. ``--check`` fails when a
stub docstring still contains that concatenation, still says a kernel mean
is taken at the training points after the binding started requiring ``x``,
or keeps the stale-PES cache-key sentence with any wording other than the
binding's.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPP = ROOT / "python" / "gpr_optim" / "_core.cpp"
PYI = ROOT / "python" / "gpr_optim" / "_core.pyi"

_CLASS_RE = re.compile(r'nb::class_<[^>\n]*>\s*\(\s*m\s*,\s*"(\w+)"', re.M)
_DEF_RE = re.compile(
    r'\.(?:def|def_static|def_prop_ro|def_prop_rw|def_ro|def_rw)\(\s*"'
)


def _parse_string(src: str, i: int) -> tuple[str, int]:
    if src[i] != '"':
        raise ValueError(f"expected string at {i}")
    i += 1
    out: list[str] = []
    while i < len(src):
        char = src[i]
        if char == "\\":
            nxt = src[i + 1]
            out.append(
                {"n": "\n", "t": "\t", '"': '"', "\\": "\\", "'": "'"}.get(nxt, nxt)
            )
            i += 2
            continue
        if char == '"':
            return "".join(out), i + 1
        out.append(char)
        i += 1
    raise ValueError("unterminated string")


def _skip(src: str, i: int) -> int:
    n = len(src)
    while i < n:
        if src[i].isspace():
            i += 1
            continue
        if src.startswith("//", i):
            nxt = src.find("\n", i)
            i = n if nxt < 0 else nxt + 1
            continue
        if src.startswith("/*", i):
            nxt = src.find("*/", i + 2)
            i = n if nxt < 0 else nxt + 2
            continue
        break
    return i


def _statement_end(src: str, start: int) -> int:
    """Index just past the semicolon that ends the statement containing start."""
    depth_p = depth_b = 0
    i = start
    n = len(src)
    while i < n:
        if src.startswith("//", i):
            i = src.find("\n", i)
            if i < 0:
                return n
            continue
        if src.startswith("/*", i):
            nxt = src.find("*/", i + 2)
            i = n if nxt < 0 else nxt + 2
            continue
        if src[i] == '"':
            _, i = _parse_string(src, i)
            continue
        char = src[i]
        if char == "(":
            depth_p += 1
        elif char == ")":
            depth_p -= 1
        elif char == "{":
            depth_b += 1
        elif char == "}":
            depth_b -= 1
        elif char == ";" and depth_p == 0 and depth_b == 0:
            return i + 1
        i += 1
    return n


def _class_spans(src: str) -> list[tuple[int, int, str]]:
    spans = []
    for match in _CLASS_RE.finditer(src):
        spans.append(
            (match.start(), _statement_end(src, match.start()), match.group(1))
        )
    return spans


def _owner_at(spans: list[tuple[int, int, str]], pos: int) -> str | None:
    for start, end, name in spans:
        if start <= pos < end:
            return name
    return None


def _binding_parts(src: str, paren: int) -> tuple[str, list[str]]:
    """Return the docstring and the dict-key literals inside one binding."""
    depth_p = depth_b = depth_k = 0
    i = paren
    n = len(src)
    arguments: list[str] = []
    pending: str | None = None
    keys: list[str] = []
    while i < n:
        if src.startswith("//", i):
            i = src.find("\n", i)
            if i < 0:
                break
            continue
        if src.startswith("/*", i):
            nxt = src.find("*/", i + 2)
            i = n if nxt < 0 else nxt + 2
            continue
        if src[i] == '"':
            text, nxt = _parse_string(src, i)
            if depth_p == 1 and depth_b == 0 and depth_k == 0:
                after = _skip(src, nxt)
                if src.startswith("_a", after):
                    pending = None
                else:
                    pending = text if pending is None else pending + text
                    if after >= n or src[after] != '"':
                        arguments.append(pending)
                        pending = None
            elif depth_k > 0 and i > 0 and src[i - 1] == "[":
                keys.append(text)
            i = nxt
            continue
        char = src[i]
        if char == "(":
            depth_p += 1
        elif char == ")":
            depth_p -= 1
            if depth_p == 0:
                break
        elif char == "{":
            depth_b += 1
        elif char == "}":
            depth_b -= 1
        elif char == "[":
            depth_k += 1
        elif char == "]":
            depth_k -= 1
        i += 1
    # The first string argument is the binding name.
    doc = "".join(arguments[1:])
    return doc, keys


def bindings(src: str) -> list[tuple[str | None, str, str, list[str]]]:
    spans = _class_spans(src)
    found = []
    for match in _DEF_RE.finditer(src):
        quote = src.find('"', match.end() - 1)
        name, _ = _parse_string(src, quote)
        paren = src.rfind("(", match.start(), quote)
        doc, keys = _binding_parts(src, paren)
        found.append((_owner_at(spans, match.start()), name, doc, keys))
    return found


def _pyi_docs(tree: ast.AST) -> dict[tuple[str | None, str], ast.Constant]:
    found: dict[tuple[str | None, str], ast.Constant] = {}

    class Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.owner: str | None = None

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            previous = self.owner
            self.owner = node.name
            self.generic_visit(node)
            self.owner = previous

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                found[(self.owner, node.name)] = node.body[0].value
            self.generic_visit(node)

    Visitor().visit(tree)
    return found


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _paragraphs(doc: str) -> list[str]:
    return [" ".join(part.split()) for part in doc.strip().split("\n\n")]


def _render(doc: str, indent: int) -> str:
    paragraphs = _paragraphs(doc)
    if len(paragraphs) == 1 and indent + 6 + len(paragraphs[0]) <= 80:
        return " " * indent + '"""' + paragraphs[0] + '"""'
    lines: list[str] = []
    opened = False
    for index, paragraph in enumerate(paragraphs):
        if index:
            lines.append("")
        current = ""
        for word in paragraph.split(" "):
            quote = 0 if opened else 3
            trial = word if not current else current + " " + word
            if len(trial) + quote <= 80 - indent:
                current = trial
                continue
            lines.append(('"""' if not opened else "") + current)
            opened = True
            current = word
        if current:
            lines.append(('"""' if not opened else "") + current)
            opened = True
    body = textwrap.indent("\n".join(lines), " " * indent)
    return body + "\n" + (" " * indent) + '"""'


def _stale(cpp_doc: str, pyi_doc: str, keys: list[str]) -> bool:
    if not pyi_doc or not cpp_doc:
        return False
    if _normalize(pyi_doc) == _normalize(cpp_doc):
        return False
    compact = re.sub(r"\s+", "", pyi_doc)
    joined = "".join(keys)
    if joined and joined in compact:
        return True
    training = "at the training points or at explicit points"
    if training in pyi_doc and training not in cpp_doc:
        return True
    # The binding and the stub share this sentence only when the stub is
    # meant to be that binding text. A paraphrase (the old factor-epoch
    # claim) must fail --check.
    cache_key = "cannot reuse a stale PES"
    return cache_key in cpp_doc or cache_key in pyi_doc


def sync(write: bool) -> list[str]:
    source = CPP.read_text(encoding="utf-8")
    pyi_text = PYI.read_text(encoding="utf-8")
    tree = ast.parse(pyi_text)
    docs = _pyi_docs(tree)
    lines = pyi_text.splitlines(keepends=True)
    replacements: list[tuple[int, int, str]] = []
    stale: list[str] = []
    for owner, name, cpp_doc, keys in bindings(source):
        node = docs.get((owner, name))
        if node is None:
            continue
        pyi_doc = node.value
        if not _stale(cpp_doc, pyi_doc, keys):
            continue
        label = f"{owner + '.' if owner else ''}{name}"
        stale.append(label)
        if not write:
            continue
        # The docstring token starts at column 0-based node.col_offset.
        rendered = _render(cpp_doc, node.col_offset)
        if not rendered.endswith("\n"):
            rendered += "\n"
        replacements.append((node.lineno, node.end_lineno or node.lineno, rendered))
    if write and replacements:
        for start, end, rendered in sorted(replacements, reverse=True):
            lines[start - 1 : end] = [rendered]
        PYI.write_text("".join(lines), encoding="utf-8")
    return stale


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    args = parser.parse_args()
    stale = sync(write=args.write)
    if args.check and stale:
        print("stale _core.pyi docstrings:", ", ".join(stale), file=sys.stderr)
        return 1
    if stale:
        print("updated", ", ".join(stale))
    else:
        print("docstrings agree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
