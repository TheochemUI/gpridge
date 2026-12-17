#!/usr/bin/env python3
"""Fail if a non-vendored file has a copyright line other than the project notice.

The notice is ``Copyright (c) gpridge developers``. Vendored trees and the
upstream eOn header keep their own copyright and are not checked.

Usage::

    python3 tools/check_copyright.py
"""

from __future__ import annotations

import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOTICE = "Copyright (c) gpridge developers"
# A notice is the word copyright followed by a parenthetical c, a year, or '='.
NOTICE_RE = re.compile(r"(?i)copyright\s*(?:" + r"\(c\)" + r"|\d{4}|=)")

# Another project's tree. A copyright there is not this project's notice.
VENDORED_PREFIXES = (
    "subprojects/",
    "thirdparty/",
    "paper/jcim/fonts/",
    "bench/quantum/evidence/",
    # ox-rst.el, downloaded by docs/export.el on the first documentation build.
    "docs/.ox-rst/",
)
# Upstream source kept in-tree, with that project's copyright alone.
VENDORED_FILES = ("THIRD_PARTY_NOTICES", "gpr/neb/eon_relax_engine.h")
SKIP_DIRS = {
    ".asv",
    ".cache",
    ".git",
    ".pixi",
    ".venv",
    "__pycache__",
    "build",
    "builddir",
    "bbdir",
    "covdir",
    "bld",
    "subprojects",
    "thirdparty",
    # Generated API HTML. A docs build in this tree is not source.
    "doxygen-html",
    "doxyYoda",
    # A local build directory. It holds the same installed copies and
    # wrap sources as a build* tree.
    "norgmin",
}


def vendored(rel: str) -> bool:
    return rel in VENDORED_FILES or rel.startswith(VENDORED_PREFIXES)


def meson_build_dir(path: str) -> bool:
    """True when path is a Meson build tree, whatever its name is.

    A directory named ``b`` is still a build tree when it holds
    ``meson-info`` or ``meson-private/coredata.dat``.
    """
    if os.path.isdir(os.path.join(path, "meson-info")):
        return True
    return os.path.isfile(os.path.join(path, "meson-private", "coredata.dat"))


def offenders(root: str) -> list[str]:
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        # build-soft and other local build trees hold installed copies of
        # headers. Those copies are not source, and a stale notice there is
        # not a source-tree failure. meson-info or coredata marks a Meson
        # build tree whose name does not start with "build".
        dirnames[:] = [
            name
            for name in dirnames
            if name not in SKIP_DIRS
            and not name.startswith(("build", ".bench-"))
            and not meson_build_dir(os.path.join(dirpath, name))
        ]
        for name in filenames:
            path = os.path.join(dirpath, name)
            rel = os.path.relpath(path, root).replace(os.sep, "/")
            if vendored(rel):
                continue
            try:
                text = open(path, encoding="utf-8").read()
            except (OSError, UnicodeDecodeError):
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if NOTICE_RE.search(line) and NOTICE not in line:
                    found.append(f"{rel}:{number}: {line.strip()}")
    return found


def main() -> int:
    os.chdir(REPO)
    found = offenders(REPO)
    if found:
        print(
            "Copyright lines must read 'Copyright (c) gpridge developers'.",
            file=sys.stderr,
        )
        for item in found:
            print(item, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
