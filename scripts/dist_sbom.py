#!/usr/bin/env python3
"""Put the in-tree build SBOM in a meson dist tree.

meson sets MESON_DIST_ROOT, MESON_SOURCE_ROOT, and MESON_BUILD_ROOT.
A configure that disabled the SBOM leaves the archive without these files.
The document lists the same components as the build SBOM of the configured
tree, read from the same in-tree library manifest and subproject metadata,
without hashing host-compiled files.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = (
    "gpridge.cdx.json",
    "gpridge.spdx.json",
    "gpridge.spdx3.json",
    "gpridge.sbom.sha256",
)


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
    manifest = build / "sbom-in-tree-libraries.json"
    if not manifest.is_file():
        raise SystemExit(
            f"{manifest} is missing; reconfigure with -Dsbom={mode} before meson dist"
        )
    project = json.loads(
        (build / "meson-info" / "intro-projectinfo.json").read_text(encoding="utf-8")
    )
    out = dist / "share" / "gpridge" / "sbom"
    out.mkdir(parents=True, exist_ok=True)
    # The digest header is a build input, not an installed document. Writing
    # it under share/ would ship it in the sdist.
    descriptor, header_name = tempfile.mkstemp(
        prefix="gpr_sbom_digest.", suffix=".h", dir=build
    )
    os.close(descriptor)
    header = Path(header_name)
    try:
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
            str(project["version"]),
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
            str(header),
            "--in-tree-manifest",
            str(manifest),
            "--source-distribution",
        ]
        python_manifest = build / "sbom-python-components.json"
        if python_manifest.is_file():
            command.extend(["--python-components", str(python_manifest)])
        subprocess.run(command, check=True)
    finally:
        header.unlink(missing_ok=True)
    package = dist / "python" / "gpr_optim" / "sbom"
    package.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        shutil.copyfile(out / name, package / name)


if __name__ == "__main__":
    main()
