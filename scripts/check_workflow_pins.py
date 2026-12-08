#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Fail if any GitHub Actions workflow uses a non-SHA-pinned external action."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USES_RE = re.compile(r"^\s*-?\s*uses:\s*([^\s#]+)")
SHA_PIN_RE = re.compile(r"^[^@\s]+@[0-9a-f]{40}$")


def check_workflow_file(path: Path) -> list[str]:
    errors: list[str] = []
    for lineno, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        match = USES_RE.match(line)
        if not match:
            continue
        ref = match.group(1).strip("'\"")
        if ref.startswith("./") or ref.startswith("docker://"):
            continue
        if not SHA_PIN_RE.match(ref):
            errors.append(f"{path.name}:{lineno}: unpinned action {ref!r}")
    return errors


def check_workflows_dir(workflows_dir: Path) -> list[str]:
    errors: list[str] = []
    for wf in sorted(workflows_dir.glob("*.y*ml")):
        errors.extend(check_workflow_file(wf))
    return errors


def main() -> int:
    errors = check_workflows_dir(ROOT / ".github" / "workflows")
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
