#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""gpr sources that include Cap'n Proto headers compile with that dependency.

use_openmp defaults to false. meson.build then rebuilds rgpot_dep through
partial_dependency(compile_args: false). pkg-config stores Cap'n Proto's
-I in those compile args, so a prefix install is not on the compiler's
default search path unless the rebuild keeps the args or depends on
capnp-rpc. Every gpr source that includes a capnp header must sit on a
target that carries that dependency.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAPNP_INCLUDE = re.compile(r'#include\s*[<"]capnp/')
TARGET_FNS = {"library", "shared_library", "static_library", "executable", "both_libraries"}


def strip_comments(text: str) -> str:
    out = []
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        if c in "'\"":
            q = c
            out.append(c)
            i += 1
            while i < n:
                out.append(text[i])
                if text[i] == "\\":
                    i += 1
                    if i < n:
                        out.append(text[i])
                        i += 1
                    continue
                if text[i] == q:
                    i += 1
                    break
                i += 1
            continue
        if c == "#":
            while i < n and text[i] != "\n":
                i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def gpr_capnp_sources(root: Path) -> list[str]:
    found = []
    for path in sorted((root / "gpr").rglob("*")):
        if path.suffix not in {".c", ".cc", ".cpp", ".cxx", ".h", ".hpp"}:
            continue
        if CAPNP_INCLUDE.search(path.read_text(encoding="utf-8", errors="replace")):
            found.append(path.relative_to(root).as_posix())
    return found


def _split_args(body: str) -> list[str]:
    args = []
    buf = []
    depth = 0
    quote = None
    i = 0
    while i < len(body):
        c = body[i]
        if quote:
            buf.append(c)
            if c == "\\":
                i += 1
                if i < len(body):
                    buf.append(body[i])
                i += 1
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        if c in "'\"":
            quote = c
            buf.append(c)
            i += 1
            continue
        if c in "([{":
            depth += 1
            buf.append(c)
        elif c in ")]}":
            depth -= 1
            buf.append(c)
        elif c == "," and depth == 0:
            args.append("".join(buf).strip())
            buf = []
        else:
            buf.append(c)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        args.append(tail)
    return args


def _calls(text: str, name: str) -> list[str]:
    """Return the argument text of each call to name( at any depth."""
    found = []
    token = name + "("
    i = 0
    while True:
        j = text.find(token, i)
        if j < 0:
            return found
        # identifier boundary
        if j > 0 and (text[j - 1].isalnum() or text[j - 1] == "_"):
            i = j + 1
            continue
        start = j + len(token)
        depth = 1
        quote = None
        k = start
        while k < len(text) and depth:
            c = text[k]
            if quote:
                if c == "\\":
                    k += 2
                    continue
                if c == quote:
                    quote = None
                k += 1
                continue
            if c in "'\"":
                quote = c
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            k += 1
        found.append(text[start : k - 1])
        i = k


def string_literals(text: str) -> list[str]:
    return [a or b for a, b in re.findall(r"'([^']*)'|\"([^\"]*)\"", text)]


def _kw(args: list[str], name: str) -> str | None:
    prefix = name + ":"
    for arg in args:
        if arg.startswith(prefix):
            return arg[len(prefix) :].strip()
    return None


class Carry:
    def __init__(self) -> None:
        # name -> frozenset of tags: 'capnp', 'rgpot'
        self.vars: dict[str, set[str]] = {}
        self.sources: dict[str, set[str]] = {}
        self.targets: list[tuple[set[str], set[str]]] = []  # sources, dep tags

    def tags_of_expr(self, expr: str) -> set[str]:
        tags: set[str] = set()
        if "dependency('capnp-rpc')" in expr or 'dependency("capnp-rpc")' in expr:
            tags.add("capnp")
        if re.search(r"\bcapnp_rpc_dep\b", expr):
            tags.add("capnp")
        if re.search(r"\brgpot_dep\b", expr):
            tags.add("rgpot")
        for name, have in self.vars.items():
            if re.search(r"\b" + re.escape(name) + r"\b", expr):
                tags |= have
        return tags


def analyse(meson_text: str) -> Carry:
    text = strip_comments(meson_text)
    carry = Carry()
    # Statements at brace/paren depth 0, split on newlines when depth 0.
    statements = []
    buf = []
    depth = 0
    quote = None
    i = 0
    while i < len(text):
        c = text[i]
        if quote:
            buf.append(c)
            if c == "\\":
                i += 1
                if i < len(text):
                    buf.append(text[i])
                i += 1
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        if c in "'\"":
            quote = c
            buf.append(c)
            i += 1
            continue
        if c in "([{":
            depth += 1
            buf.append(c)
        elif c in ")]}":
            depth = max(0, depth - 1)
            buf.append(c)
        elif c == "\n" and depth == 0:
            stmt = "".join(buf).strip()
            if stmt:
                statements.append(stmt)
            buf = []
        else:
            buf.append(c)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        statements.append(tail)

    assign = re.compile(
        r"^([A-Za-z_][A-Za-z0-9_]*)\s*(\+?=)\s*(.*)$", re.S
    )
    for stmt in statements:
        # drop a leading foreach/if/else/endif/endforeach keyword line that
        # stayed glued? statements are line-split only at depth 0, so
        # `if foo` is its own statement and the body lines are too.
        m = assign.match(stmt)
        if m:
            name, op, rhs = m.group(1), m.group(2), m.group(3).strip()
            tags = carry.tags_of_expr(rhs)
            # The subproject rgpot_dep publishes Cap'n Proto's include.
            # partial_dependency(compile_args: false) drops the pkg-config
            # -I. Keeping those args, or naming capnp-rpc on the rebuilt
            # dependency, puts the include back.
            if "get_variable('rgpot_dep')" in rhs or 'get_variable("rgpot_dep")' in rhs:
                tags.add("capnp")
                tags.add("rgpot")
            if "partial_dependency" in rhs and "rgpot_dep_no_openmp" in rhs:
                names_capnp = (
                    "dependency('capnp-rpc')" in rhs
                    or 'dependency("capnp-rpc")' in rhs
                    or re.search(r"\bcapnp_rpc_dep\b", rhs) is not None
                )
                if re.search(r"compile_args\s*:\s*false", rhs):
                    if names_capnp:
                        tags.add("capnp")
                    else:
                        tags.discard("capnp")
                else:
                    tags.add("capnp")
            srcs = set()
            for call in _calls(rhs, "files"):
                srcs.update(p for p in string_literals(call) if p.startswith("gpr/"))
            srcs.update(p for p in string_literals(rhs) if p.startswith("gpr/"))
            for other, have in list(carry.sources.items()):
                if re.search(r"\b" + re.escape(other) + r"\b", rhs):
                    srcs |= have
            if op == "=":
                carry.vars[name] = set(tags)
                if srcs or "files(" in rhs or name in carry.sources:
                    carry.sources[name] = set(srcs)
            else:
                carry.vars.setdefault(name, set()).update(tags)
                if srcs:
                    carry.sources.setdefault(name, set()).update(srcs)
            # A target call may be the right-hand side. Fall through.
        for fn in TARGET_FNS:
            calls = _calls(stmt, fn)
            # _calls finds nested too; the statement may be `name = library(...)`
            for body in calls:
                args = _split_args(body)
                if len(args) < 2:
                    continue
                src_expr = args[1]
                dep_expr = _kw(args, "dependencies") or ""
                srcs = set(p for p in string_literals(src_expr) if p.startswith("gpr/"))
                for other, have in carry.sources.items():
                    if re.search(r"\b" + re.escape(other) + r"\b", src_expr):
                        srcs |= have
                for call in _calls(src_expr, "files"):
                    srcs.update(p for p in string_literals(call) if p.startswith("gpr/"))
                tags = carry.tags_of_expr(dep_expr)
                carry.targets.append((srcs, tags))
    return carry


class CapnpIncludeDepTest(unittest.TestCase):
    def test_gpr_capnp_sources_sit_on_targets_with_the_dep(self):
        sources = gpr_capnp_sources(ROOT)
        self.assertTrue(sources)
        meson = (ROOT / "meson.build").read_text(encoding="utf-8")
        carry = analyse(meson)
        # The non-OpenMP rebuild is the rgpot_dep in effect by default.
        rgpot_tags = carry.vars.get("rgpot_dep", set())
        missing = []
        for src in sources:
            owners = [tags for srcs, tags in carry.targets if src in srcs]
            if not owners:
                missing.append(f"{src}: no target")
                continue
            ok = False
            for tags in owners:
                if "capnp" in tags:
                    ok = True
                if "rgpot" in tags and "capnp" in rgpot_tags:
                    ok = True
            if not ok:
                missing.append(f"{src}: targets {owners} rgpot_dep {rgpot_tags}")
        self.assertEqual(missing, [], "\n".join(missing))


if __name__ == "__main__":
    unittest.main()
