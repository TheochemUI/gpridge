#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Copy a shared library and retarget a run path that was relative to it.

The rgpot subproject records DT_RUNPATH with $ORIGIN meaning the
directory of librgpot.so.<version> in CppCore. gpridge copies that file
to the build root under the SONAME and installs the copy. $ORIGIN in
those two places is not CppCore, so the relative prefix no longer names
the directory that holds libcapnp-rpc. Resolve each $ORIGIN entry
against the source file, drop entries that land inside the build tree,
and keep the absolute directory. $ORIGIN stays first so a sibling
installed beside the copy is still found.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys


def _resolved(entry: str, source_dir: str) -> str:
    for token in ("$ORIGIN", "${ORIGIN}"):
        if entry == token:
            return source_dir
        prefix = token + "/"
        if entry.startswith(prefix):
            return os.path.normpath(os.path.join(source_dir, entry[len(prefix) :]))
    return entry


def run_path(current: str, source: str, build_root: str) -> str:
    """$ORIGIN, then absolute entries of ``current`` outside ``build_root``."""
    source_dir = os.path.dirname(os.path.realpath(source))
    build = os.path.realpath(build_root) if build_root else ""
    kept = ["$ORIGIN"]
    for entry in current.split(":"):
        if not entry:
            continue
        resolved = _resolved(entry, source_dir)
        if not os.path.isabs(resolved):
            continue
        real = os.path.realpath(resolved)
        if build and (real == build or real.startswith(build + os.sep)):
            continue
        if real not in kept:
            kept.append(real)
    return ":".join(kept)


def main() -> int:
    if len(sys.argv) != 3:
        print(
            "usage: relocate_shipped_library.py SOURCE DEST",
            file=sys.stderr,
        )
        return 2
    source, dest = sys.argv[1], sys.argv[2]
    patchelf = shutil.which("patchelf")
    if patchelf is None:
        print("relocate_shipped_library: patchelf is required", file=sys.stderr)
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
    shutil.copy2(source, dest)
    os.chmod(dest, os.stat(dest).st_mode | stat.S_IWUSR)
    current = subprocess.run(
        [patchelf, "--print-rpath", source],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    updated = run_path(current, source, os.environ.get("MESON_BUILD_ROOT", ""))
    subprocess.run([patchelf, "--set-rpath", updated, dest], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
