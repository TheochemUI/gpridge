#!/usr/bin/env python3
"""Install generated SBOM files into the Python package."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

NAMES = (
    "gpridge.cdx.json",
    "gpridge.spdx.json",
    "gpridge.spdx3.json",
    "gpridge.sbom.sha256",
)


def main() -> None:
    build = Path(sys.argv[1])
    destination = Path(sys.argv[2])
    destdir = os.environ.get("DESTDIR")
    if destdir:
        destination = Path(destdir) / destination.relative_to(destination.anchor)
    destination.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        shutil.copyfile(build / name, destination / name)


if __name__ == "__main__":
    main()
