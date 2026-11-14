# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""Fail when ASE's own trajectory or an unscoped ase.io call comes back.

``format='readcon-con'`` is the ASE call that stays. Any other format
has to be named in ``ASE_ONLY_FORMATS`` with the reason it cannot go
through readcon.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCAN_SUFFIXES = {".py", ".pyi", ".md", ".rst", ".ipynb"}
SKIP_PARTS = {
    ".git",
    ".pixi",
    "__pycache__",
    "build",
    "builddir",
    "bbdir",
    "subprojects",
    "doctrees",
    "target",
}
# This file contains the patterns it searches for.
SKIP_FILES = {"python/tests/test_ase_io_guard.py"}

# Genuine ASE-only formats. readcon does not write these bytes.
ASE_ONLY_FORMATS = {
    ("paper/jcim/rerun_pt.py", "eon"): (
        "The JCIM rerun restages optbench archives in ASE's eon dialect "
        "and returns those bytes. readcon writes CON spec v3, a different "
        "file, so this round trip stays on format='eon'."
    ),
}


def _strip_hash_comments(text: str) -> str:
    out = []
    i = 0
    quote = None
    while i < len(text):
        char = text[i]
        if quote is not None:
            out.append(char)
            if char == "\\":
                if i + 1 < len(text):
                    out.append(text[i + 1])
                    i += 2
                    continue
            elif char == quote:
                quote = None
            i += 1
            continue
        if char in {"'", '"'}:
            if text.startswith(char * 3, i):
                quote = char * 3
                out.append(quote)
                i += 3
                continue
            quote = char
            out.append(char)
            i += 1
            continue
        if char == "#":
            while i < len(text) and text[i] != "\n":
                i += 1
            continue
        out.append(char)
        i += 1
    return "".join(out)


def _import_block(text: str, start: int) -> tuple[str, int]:
    if text[start] != "(":
        end = text.find("\n", start)
        if end < 0:
            end = len(text)
        return text[start:end], end
    depth = 0
    for index in range(start, len(text)):
        if text[index] == "(":
            depth += 1
        elif text[index] == ")":
            depth -= 1
            if depth == 0:
                return text[start : index + 1], index + 1
    return text[start:], len(text)


def _aliases(text: str) -> tuple[set[str], set[str], list[str]]:
    """Local names for ase.io read and write, plus Trajectory imports."""
    reads: set[str] = set()
    writes: set[str] = set()
    problems: list[str] = []
    for match in re.finditer(
        r"from\s+ase\.io(?:\.trajectory)?\s+import\s+", text
    ):
        block, _end = _import_block(text, match.end())
        if re.search(r"\bTrajectory(?:Writer)?\b", block):
            problems.append("imports an ASE trajectory type")
        for piece in block.replace("(", " ").replace(")", " ").split(","):
            name = piece.strip()
            if not name or name.startswith("#"):
                continue
            parts = name.split()
            if len(parts) == 3 and parts[1] == "as":
                imported, local = parts[0], parts[2]
            elif len(parts) == 1:
                imported = local = parts[0]
            else:
                continue
            if imported == "read":
                reads.add(local)
            elif imported == "write":
                writes.add(local)
    for match in re.finditer(r"import\s+ase\.io(?:\s+as\s+(\w+))?", text):
        alias = match.group(1) or "ase.io"
        reads.add(f"{alias}.read")
        writes.add(f"{alias}.write")
    if re.search(r"(?<!Con)TrajectoryWriter\b", text):
        problems.append("names TrajectoryWriter")
    if re.search(r"\base\.io\.trajectory\b", text):
        problems.append("references ase.io.trajectory")
    return reads, writes, problems


def _call_arguments(text: str, open_paren: int) -> str:
    depth = 0
    quote = None
    i = open_paren
    while i < len(text):
        char = text[i]
        if quote is not None:
            if char == "\\":
                i += 2
                continue
            if text.startswith(quote, i):
                i += len(quote)
                quote = None
                continue
            i += 1
            continue
        if char in {"'", '"'}:
            quote = char * 3 if text.startswith(char * 3, i) else char
            i += len(quote)
            continue
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return text[open_paren + 1 : i]
        i += 1
    return text[open_paren + 1 :]


def violations_in_text(text: str, relpath: str) -> list[str]:
    text = _strip_hash_comments(text)
    reads, writes, problems = _aliases(text)
    names = sorted(reads | writes, key=len, reverse=True)
    if names:
        pattern = "|".join(re.escape(name) for name in names)
        call_re = re.compile(rf"(?<![\w.])(?:{pattern})\s*\(")
        for match in call_re.finditer(text):
            arguments = _call_arguments(text, match.end() - 1)
            found = re.search(r"format\s*=\s*([\"'])([^\"']+)\1", arguments)
            if found is None:
                problems.append(f"{match.group(0)} has no format=")
                continue
            fmt = found.group(2)
            if fmt == "readcon-con":
                continue
            reason = ASE_ONLY_FORMATS.get((relpath, fmt))
            if reason:
                continue
            problems.append(f"{match.group(0)} uses format={fmt!r}")
    return [f"{relpath}: {problem}" for problem in problems]


def tree_violations(root: Path = ROOT) -> list[str]:
    found: list[str] = []
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix not in SCAN_SUFFIXES:
            continue
        rel = path.relative_to(root).as_posix()
        if rel in SKIP_FILES:
            continue
        if any(part in SKIP_PARTS for part in Path(rel).parts):
            continue
        found.extend(violations_in_text(path.read_text(encoding="utf-8", errors="replace"), rel))
    return found


def test_the_tree_has_no_unscoped_ase_io():
    assert ASE_ONLY_FORMATS
    for (_path, _fmt), reason in ASE_ONLY_FORMATS.items():
        assert reason.strip()
    assert tree_violations() == []


def test_the_guard_rejects_a_bare_read_and_allows_readcon_con(tmp_path):
    bare = "from ase.io import read\natoms = read('reactant.con')\n"
    scoped = (
        "from ase.io import read\n"
        "atoms = read('reactant.con', format='readcon-con')\n"
    )
    eon = "import ase.io\nase.io.read(path, format='eon')\n"
    trajectory = "from ase.io import Trajectory\ntraj = Trajectory('x.traj', 'w')\n"
    assert violations_in_text(bare, "scripts/example.py")
    assert violations_in_text(scoped, "scripts/example.py") == []
    assert violations_in_text(eon, "paper/jcim/rerun_pt.py") == []
    assert violations_in_text(eon, "scripts/example.py")
    assert violations_in_text(trajectory, "python/gpr_optim/_observers.py")
    kept = "class ConTrajectoryWriter:\n    pass\n"
    assert violations_in_text(kept, "python/gpr_optim/_observers.py") == []
    sample = tmp_path / "sample.py"
    sample.write_text(bare, encoding="utf-8")
    assert violations_in_text(sample.read_text(encoding="utf-8"), "sample.py")
