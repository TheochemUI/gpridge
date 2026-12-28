# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The relocation testset must pass a compiled-module flag this Julia accepts."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
HELPER = ROOT / "julia" / "GPRidge.jl" / "test" / "compiled_modules.jl"


def _julia_exes() -> list[str]:
    found: list[str] = []
    for candidate in (
        os.environ.get("JULIA", ""),
        str(Path.home() / "julia" / "1.10" / "bin" / "julia"),
        str(Path.home() / "julia" / "1.11" / "bin" / "julia"),
        shutil.which("julia") or "",
    ):
        if candidate and Path(candidate).is_file() and candidate not in found:
            found.append(candidate)
    return found


def _julia_params():
    found = _julia_exes()
    if found:
        return found
    return [
        pytest.param(
            None,
            marks=pytest.mark.skip(reason="julia is not installed"),
        )
    ]


@pytest.mark.parametrize("julia", _julia_params())
def test_compiled_modules_reuse_flag_runs(julia):
    script = (
        "include(ARGS[1])\n"
        "flag = compiled_modules_reuse_flag()\n"
        "println(flag)\n"
        "out = readchomp(`$(Base.julia_cmd()) --startup-file=no $flag -e 'println(1)'`)\n"
        "println(out)\n"
        "println(VERSION)\n"
    )
    proc = subprocess.run(
        [julia, "--startup-file=no", "-e", script, str(HELPER)],
        check=True,
        capture_output=True,
        text=True,
    )
    flag, value, version = proc.stdout.splitlines()
    assert value == "1"
    if version.startswith("1.10"):
        assert flag == "--compiled-modules=yes"
    elif version.startswith("1.11"):
        assert flag == "--compiled-modules=existing"
