#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Fail when a program built alone lacks a library it opens at run time.

librgpot opens liblinkcell and libminimage from its own directory, so no link
line of a driver names them. ``ninja -t inputs TARGET`` lists every file that
a build of TARGET brings up to date; each LIBRARY has to be among them.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def relative(path: Path, builddir: Path) -> str:
    return os.path.relpath(path, builddir)


def missing(inputs: set[str], libraries: list[str]) -> list[str]:
    return [library for library in libraries if library not in inputs]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ninja", default="ninja")
    parser.add_argument("--builddir", type=Path, required=True)
    parser.add_argument("--library", type=Path, action="append", required=True)
    parser.add_argument("targets", type=Path, nargs="+")
    args = parser.parse_args()
    libraries = [relative(library, args.builddir) for library in args.library]
    failed = False
    for target in args.targets:
        name = relative(target, args.builddir)
        proc = subprocess.run(
            [args.ninja, "-C", str(args.builddir), "-t", "inputs", name],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            detail = proc.stderr.strip() or f"exit {proc.returncode}"
            print(f"ninja -t inputs {name} failed: {detail}", file=sys.stderr)
            return 1
        for library in missing(set(proc.stdout.splitlines()), libraries):
            print(f"a build of {name} alone leaves out {library}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
