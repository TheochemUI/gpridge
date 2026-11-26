#!/usr/bin/env python3
"""Regression checks for the vendored SLATE patch series."""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

import build_slate_prefix as build

PATCH_NAMES = (
    "slate-trtri-dependencies.patch",
    "slate-deterministic-host-tiles.patch",
)
HUNK_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@")


def _targets(patch: Path) -> set[str]:
    return {
        line.removeprefix("--- a/")
        for line in patch.read_text().splitlines()
        if line.startswith("--- a/")
    }


def _materialize_preimages(patch: Path, root: Path) -> None:
    current: list[str] | None = None
    lines_by_path: dict[str, list[str]] = {}
    in_hunk = False
    for line in patch.read_text().splitlines():
        if line.startswith("--- a/"):
            path = line.removeprefix("--- a/")
            current = lines_by_path.setdefault(path, [])
            in_hunk = False
            continue
        match = HUNK_RE.match(line)
        if match:
            assert current is not None
            old_start = int(match.group(1))
            assert len(current) <= old_start - 1
            current.extend("\n" for _ in range(old_start - 1 - len(current)))
            in_hunk = True
            continue
        if not in_hunk or current is None or line.startswith("\\"):
            continue
        if line.startswith((" ", "-")):
            current.append(line[1:] + "\n")
        elif not line.startswith("+"):
            in_hunk = False

    for relative, contents in lines_by_path.items():
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("".join(contents))


def main() -> int:
    patches = Path(__file__).resolve().parent.parent / "patches"
    paths = [patches / name for name in PATCH_NAMES]
    seen: set[str] = set()
    for patch in paths:
        targets = _targets(patch)
        overlap = seen & targets
        assert not overlap, f"SLATE patches overlap in {sorted(overlap)}"
        seen.update(targets)

    with tempfile.TemporaryDirectory() as raw:
        source = Path(raw)
        for patch in paths:
            _materialize_preimages(patch, source)
        build.apply_source_patches(source, os.environ.copy())
        build.apply_source_patches(source, os.environ.copy())

    print("test_build_slate_prefix: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
