"""A sanitized configure must refuse an IRA built with another compiler.

IRA is built from Fortran and inherits b_sanitize, so libira.so links the
Fortran compiler's sanitizer runtime. With Clang for the rest of the build
that is a second ASan runtime in one process, and gprn, which links
libira.so, aborts with "linked against incompatible ASan runtimes". The
configure step has to say so and name the option that avoids it.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

for tool in ("meson", "clang", "clang++", "gfortran"):
    if shutil.which(tool) is None:
        pytest.skip(f"{tool} is not installed", allow_module_level=True)


def _configure(build_dir, *options):
    env = os.environ.copy()
    for name in ("LD_PRELOAD", "ASAN_OPTIONS", "UBSAN_OPTIONS", "LSAN_OPTIONS"):
        env.pop(name, None)
    env.update(CC="clang", CXX="clang++", FC="gfortran")
    return subprocess.run(
        [
            "meson",
            "setup",
            str(build_dir),
            str(ROOT),
            "--wrap-mode=nodownload",
            "--buildtype=debugoptimized",
            "-Db_lundef=false",
            "-Db_sanitize=address,undefined",
            "-Dwith_ira=true",
            *options,
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_clang_asan_configure_with_a_gfortran_ira_is_an_error(tmp_path):
    result = _configure(tmp_path / "build")
    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert "-Dwith_ira=false" in output, output
    assert "incompatible ASan runtimes" in output, output
