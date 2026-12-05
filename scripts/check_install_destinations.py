#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Fail when two build outputs install to the same path.

Reads ``meson introspect --installed``. Meson installs the files one after
another, so a second source for one destination silently replaces the
first, and which one survives depends on the install order.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def duplicates(installed: dict[str, str]) -> dict[str, list[str]]:
    sources: dict[str, list[str]] = defaultdict(list)
    for source, dest in installed.items():
        sources[dest].append(source)
    return {dest: sorted(srcs) for dest, srcs in sources.items() if len(srcs) > 1}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--builddir", type=Path, required=True)
    parser.add_argument("--meson", default="meson")
    args = parser.parse_args()
    proc = subprocess.run(
        [args.meson, "introspect", "--installed", str(args.builddir)],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}"
        print(f"meson introspect --installed failed: {detail}", file=sys.stderr)
        return 1
    clashes = duplicates(json.loads(proc.stdout))
    for dest, srcs in sorted(clashes.items()):
        print(f"{dest} is installed from {len(srcs)} sources:", file=sys.stderr)
        for src in srcs:
            print(f"  {src}", file=sys.stderr)
    return 1 if clashes else 0


if __name__ == "__main__":
    sys.exit(main())
