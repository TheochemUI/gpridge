# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers

"""The ``_core`` stub and the compiled module have the same public names."""

from __future__ import annotations

import ast
import builtins
from pathlib import Path

import gpridge._core as core

STUB = Path(__file__).resolve().parents[1] / "gpridge" / "_core.pyi"
TREE = ast.parse(STUB.read_text(encoding="utf-8"))

# Callback type aliases that only the stub needs.
STUB_ONLY = {"ForceFn", "RgPotFn"}


def defined_names(body: list[ast.stmt]) -> set[str]:
    names: set[str] = set()
    for node in body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(t.id for t in targets if isinstance(t, ast.Name))
    return names


def public(names) -> set[str]:
    return {name for name in names if not name.startswith("_")}


def test_stub_uses_only_defined_names():
    known = defined_names(TREE.body) | set(dir(builtins))
    for node in TREE.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            known.update(alias.asname or alias.name for alias in node.names)
    unknown = {
        f"{node.id} (line {node.lineno})"
        for node in ast.walk(TREE)
        if isinstance(node, ast.Name) and node.id not in known
        if isinstance(node.ctx, ast.Load)
    }
    assert not unknown


def test_stub_and_module_have_the_same_public_names():
    stub = public(defined_names(TREE.body)) - STUB_ONLY
    module = public(vars(core))
    missing = module - stub
    extra = stub - module
    for node in TREE.body:
        cls = getattr(core, getattr(node, "name", ""), None)
        if isinstance(node, ast.ClassDef) and cls is not None:
            members = public(defined_names(node.body))
            missing |= {f"{node.name}.{n}" for n in public(vars(cls)) - members}
            extra |= {f"{node.name}.{n}" for n in members if not hasattr(cls, n)}
    assert not missing, f"not in _core.pyi: {sorted(missing)}"
    assert not extra, f"only in _core.pyi: {sorted(extra)}"
