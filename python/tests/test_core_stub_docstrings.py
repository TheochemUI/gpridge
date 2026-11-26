# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers

"""Every public name in the hand-curated ``_core`` stub has a docstring."""

from __future__ import annotations

import ast
from pathlib import Path

STUB = Path(__file__).resolve().parents[1] / "gpr_optim" / "_core.pyi"


def public_names(tree: ast.AST) -> list[tuple[str, ast.AST]]:
    found: list[tuple[str, ast.AST]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            found.append((node.name, node))
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and not item.name.startswith("_"):
                    found.append((f"{node.name}.{item.name}", item))
        elif isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            found.append((node.name, node))
    return found


def test_core_stub_public_names_have_docstrings():
    tree = ast.parse(STUB.read_text(encoding="utf-8"))
    missing = [
        name for name, node in public_names(tree) if ast.get_docstring(node) is None
    ]
    assert not missing, (
        f"{len(missing)} public _core.pyi names have no docstring:\n"
        + "\n".join(missing)
    )
