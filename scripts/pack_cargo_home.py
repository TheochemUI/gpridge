#!/usr/bin/env python3
"""Copy the wheel cargo home into the meson dist.

``scripts/vendor_sdist_deps.py`` fills ``subprojects/cargo-home`` with
the crate cache for the wheel targets. That directory is gitignored, so
``git archive`` leaves it out and this script puts it back. A dist made
without the cache (a normal source archive) skips the copy.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path


def main() -> None:
    source_root = Path(os.environ["MESON_SOURCE_ROOT"])
    dist_root = Path(os.environ["MESON_DIST_ROOT"])
    src = source_root / "subprojects" / "cargo-home"
    if not src.is_dir():
        print("pack_cargo_home: no subprojects/cargo-home, leaving the dist unchanged")
        return
    dest = dist_root / "subprojects" / "cargo-home"
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    # Cargo reconstructs registry/src from the registry cache and Git working
    # copies from the Git object cache or the standalone source replacements.
    git_cache = "git-vendor" if (src / "git-vendor").is_dir() else "git/db"
    for relative in ("registry/cache", "registry/index", git_cache):
        cache = src / relative
        if cache.is_dir():
            ignore = None
            if relative == "git/db":
                ignore = shutil.ignore_patterns(
                    "config", "config.worktree", "hooks", "logs", "FETCH_HEAD", "*.lock"
                )
            shutil.copytree(cache, dest / relative, ignore=ignore)
    config = src / "config.toml"
    if config.is_file():
        shutil.copy2(config, dest / config.name)
    print(f"pack_cargo_home: copied {src} -> {dest}")


if __name__ == "__main__":
    main()
