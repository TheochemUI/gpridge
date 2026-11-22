# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The wheel carries the meson-python METADATA record and no second copy."""

from __future__ import annotations

import os
import subprocess
import sys
import tomllib
import zipfile
from email.parser import Parser
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]


def test_wheel_metadata_is_a_single_meson_python_record(tmp_path):
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    out = tmp_path / "dist"
    env = os.environ.copy()
    env["OPENBLAS_CORETYPE"] = "Haswell"
    env["OPENBLAS_NUM_THREADS"] = "1"
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--no-isolation",
            "--outdir",
            str(out),
        ],
        check=False,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, (done.stdout + done.stderr)[-4000:]
    wheels = sorted(out.glob("*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as archive:
        names = [
            name
            for name in archive.namelist()
            if PurePosixPath(name).name == "METADATA"
        ]
        assert len(names) == 1
        assert PurePosixPath(names[0]).parts[-2].endswith(".dist-info")
        text = archive.read(names[0]).decode("utf-8")
    message = Parser().parsestr(text)
    assert message["Summary"] == project["description"]
    assert message["Requires-Python"] == project["requires-python"]
    assert "numpy" in (message.get_all("Requires-Dist") or [])
