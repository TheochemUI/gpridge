#!/usr/bin/env python3
"""Put the in-tree build SBOM in a meson dist tree.

meson sets MESON_DIST_ROOT, MESON_SOURCE_ROOT, and MESON_BUILD_ROOT.
A configure that disabled the SBOM leaves the archive without these files.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    dist = Path(os.environ["MESON_DIST_ROOT"])
    source = Path(os.environ.get("MESON_SOURCE_ROOT", ROOT))
    build = Path(os.environ["MESON_BUILD_ROOT"])
    mode_file = build / "sbom-mode.txt"
    mode = (
        mode_file.read_text(encoding="utf-8").strip() if mode_file.is_file() else "auto"
    )
    if mode == "disabled":
        return
    out = dist / "share" / "gpridge" / "sbom"
    out.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(ROOT / "scripts" / "gen_in_tree_sbom.py"),
        "--source-root",
        str(source),
        "--meson-info",
        str(build / "meson-info"),
        "--name",
        "gpr_optim",
        "--version",
        _version(source),
        "--license",
        "MIT",
        "--cdx",
        str(out / "gpridge.cdx.json"),
        "--spdx",
        str(out / "gpridge.spdx.json"),
        "--spdx3",
        str(out / "gpridge.spdx3.json"),
        "--sha",
        str(out / "gpridge.sbom.sha256"),
        "--header",
        str(out / "gpr_sbom_digest.h"),
        "--in-tree-manifest",
        str(build / "sbom-in-tree-libraries.json"),
    ]
    subprocess.run(command, check=True)
    package = dist / "python" / "gpr_optim" / "sbom"
    package.mkdir(parents=True, exist_ok=True)
    for name in (
        "gpridge.cdx.json",
        "gpridge.spdx.json",
        "gpridge.spdx3.json",
        "gpridge.sbom.sha256",
    ):
        shutil.copyfile(out / name, package / name)


def _version(source: Path) -> str:
    for line in (source / "meson.build").read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("version:"):
            return stripped.split("'")[1]
    return "0"


if __name__ == "__main__":
    main()
