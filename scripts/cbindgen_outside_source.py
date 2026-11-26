#!/usr/bin/env python3
"""Write the anneal pin's C header outside the wrap checkout.

The pin's default cbindgen target passes an absolute ``--output`` of
``<checkout>/include/anneal-core.h``. That file is not part of the pin,
so a full build leaves it untracked in the wrap checkout. The parent
compiles the header cbindgen writes in the build tree. Meson runs this
program instead of cbindgen: every other invocation is passed through,
and that one output is placed at ``anneal-header-outside-source/anneal-core.h``
under Meson's working directory, the build root. The source path is never
the fallback.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def _anneal_root(path: Path) -> Path | None:
    """Return the checkout root when path is its generated C header."""
    resolved = path if path.is_absolute() else Path.cwd() / path
    resolved = resolved.resolve()
    if resolved.name != "anneal-core.h" or resolved.parent.name != "include":
        return None
    root = resolved.parent.parent
    cargo = root / "Cargo.toml"
    if not cargo.is_file():
        return None
    for line in cargo.read_text(encoding="utf-8", errors="replace").splitlines():
        if line == 'name = "anneal-core"':
            return root
    return None


def _outside(original: str) -> str:
    root = _anneal_root(Path(original))
    if root is None:
        return original
    cwd = Path.cwd().resolve()
    if cwd == root or root in cwd.parents:
        sys.stderr.write(
            "cbindgen_outside_source: the working directory is inside the "
            f"anneal checkout ({cwd}); refusing to write {original}\n"
        )
        sys.exit(1)
    dest = cwd / "anneal-header-outside-source" / "anneal-core.h"
    if dest == root or root in dest.parents:
        sys.stderr.write(
            f"cbindgen_outside_source: {dest} is inside the anneal checkout\n"
        )
        sys.exit(1)
    dest.parent.mkdir(parents=True, exist_ok=True)
    return str(dest)


def rewrite(args: list[str]) -> list[str]:
    rewritten: list[str] = []
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--output":
            if index + 1 >= len(args):
                sys.stderr.write(
                    "cbindgen_outside_source: --output is missing its path\n"
                )
                sys.exit(1)
            rewritten.append(arg)
            rewritten.append(_outside(args[index + 1]))
            index += 2
            continue
        if arg.startswith("--output="):
            rewritten.append("--output=" + _outside(arg.split("=", 1)[1]))
            index += 1
            continue
        rewritten.append(arg)
        index += 1
    return rewritten


def main() -> None:
    real = shutil.which("cbindgen")
    if real is None:
        sys.stderr.write("cbindgen_outside_source: cbindgen is not on PATH\n")
        sys.exit(127)
    os.execv(real, [real, *rewrite(sys.argv[1:])])


if __name__ == "__main__":
    main()
