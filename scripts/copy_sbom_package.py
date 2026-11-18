#!/usr/bin/env python3
"""Copy installed SBOM outputs into the Python package build directory.

Arguments are pairs of destination, source. Meson calls this so the wheel
and the installed package both carry the documents eb-stack wrote.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path


def main() -> None:
    args = sys.argv[1:]
    if len(args) % 2 != 0 or not args:
        raise SystemExit("usage: copy_sbom_package.py DEST SRC [DEST SRC...]")
    for dest, source in zip(args[0::2], args[1::2]):
        target = Path(dest)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


if __name__ == "__main__":
    main()
