#!/usr/bin/env python3
"""Install engine libraries only when this build produced them.

``meson install --no-rebuild`` errors if an install target's output is
missing. Optional engines (``use_lammps=auto`` with no ``liblammps_engine.so``,
and every driver under ``engines/<name>/``) are therefore not install
targets. This script copies a file only when it is already in the build tree.
"""

from __future__ import annotations

import os
import shutil
import sys


def destination(prefix: str, path: str) -> str:
    if os.path.isabs(path):
        destdir = os.environ.get("DESTDIR", "")
        return os.path.join(destdir, path.lstrip(os.sep)) if destdir else path
    return os.path.join(prefix, path)


def copy_if_present(src: str, destdir: str) -> None:
    if not os.path.isfile(src):
        return
    if os.environ.get("MESON_INSTALL_DRY_RUN"):
        return
    os.makedirs(destdir, exist_ok=True)
    shutil.copy2(src, os.path.join(destdir, os.path.basename(src)))


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: install_built_engines.py LIBDIR BINDIR", file=sys.stderr)
        return 2
    prefix = os.environ["MESON_INSTALL_DESTDIR_PREFIX"]
    build = os.environ["MESON_BUILD_ROOT"]
    libdir = destination(prefix, sys.argv[1])
    bindir = destination(prefix, sys.argv[2])
    for name in ("liblammps_engine.so", "libcpmd_engine.so", "libcp2k_engine.so"):
        copy_if_present(os.path.join(build, name), libdir)
    engines = os.path.join(build, "subprojects", "rgpot", "engines")
    if os.path.isdir(engines):
        copy_if_present(os.path.join(engines, "rgpot-lj"), bindir)
        for dirpath, dirnames, filenames in os.walk(engines):
            dirnames[:] = [name for name in dirnames if not name.endswith(".p")]
            for filename in filenames:
                if filename.endswith(".so"):
                    copy_if_present(os.path.join(dirpath, filename), libdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
