# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""R and Julia load the installed librgpot SONAME, not a fixed suffix."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "linux",
    reason="ELF SONAME / DT_NEEDED test requires Linux",
)

ROOT = Path(__file__).resolve().parents[2]
CONFIGURE = ROOT / "r" / "gpridge"
LIBRARY_JL = ROOT / "julia" / "GPRidge.jl" / "src" / "library.jl"


def _julia() -> str:
    env = os.environ.get("JULIA", "")
    if env and Path(env).is_file():
        return env
    home = Path.home() / "julia" / "1.10" / "bin" / "julia"
    if home.is_file():
        return str(home)
    found = shutil.which("julia")
    if found:
        return found
    pytest.skip("julia is not installed")


def _stage(tmp_path: Path, soname: str | None) -> tuple[Path, Path]:
    libdir = tmp_path / "lib"
    libdir.mkdir()
    (tmp_path / "rgpot9.c").write_text("void rgpot_anchor(void) {}\n")
    (tmp_path / "rgpot6.c").write_text("void rgpot_anchor(void) {}\n")
    (tmp_path / "gpr.c").write_text(
        "void rgpot_anchor(void);\nvoid gpr_anchor(void) { rgpot_anchor(); }\n"
    )
    subprocess.run(
        [
            "gcc",
            "-shared",
            "-fPIC",
            "-Wl,-soname,librgpot.so.9",
            "-o",
            str(libdir / "librgpot.so.9"),
            str(tmp_path / "rgpot9.c"),
        ],
        check=True,
    )
    subprocess.run(
        [
            "gcc",
            "-shared",
            "-fPIC",
            "-Wl,-soname,librgpot.so.6",
            "-o",
            str(libdir / "librgpot.so.6"),
            str(tmp_path / "rgpot6.c"),
        ],
        check=True,
    )
    subprocess.run(
        [
            "gcc",
            "-shared",
            "-fPIC",
            "-o",
            str(libdir / "libgpridge.so"),
            str(tmp_path / "gpr.c"),
            f"-L{libdir}",
            "-l:librgpot.so.9",
            f"-Wl,-rpath-link,{libdir}",
        ],
        check=True,
    )
    needed = subprocess.run(
        ["readelf", "-d", str(libdir / "libgpridge.so")],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    assert "librgpot.so.9" in needed
    assert "RPATH" not in needed and "RUNPATH" not in needed
    pc_dir = libdir / "pkgconfig"
    pc_dir.mkdir()
    variable = f"rgpot_soname={soname}\n" if soname else ""
    (pc_dir / "gpridge.pc").write_text(
        f"prefix={tmp_path}\n"
        f"libdir={libdir}\n"
        f"includedir={tmp_path / 'include'}\n"
        f"{variable}"
        "Name: gpridge\n"
        "Description: test fixture\n"
        "Version: 0.0.0\n"
        "Libs: -L${libdir} -lgpridge\n"
        "Cflags: -I${includedir}\n"
    )
    return libdir, pc_dir


def _pkg_env(pc_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PKG_CONFIG_PATH"] = str(pc_dir)
    env["PKG_CONFIG_LIBDIR"] = str(pc_dir)
    return env


def _configure(tmp_path: Path, pc_dir: Path) -> str:
    pkg = tmp_path / "gpridge"
    shutil.copytree(CONFIGURE, pkg)
    configure = pkg / "configure"
    configure.chmod(0o755)
    subprocess.run(
        [str(configure)],
        check=True,
        cwd=pkg,
        env=_pkg_env(pc_dir),
        capture_output=True,
        text=True,
    )
    return (pkg / "src" / "Makevars").read_text(encoding="utf-8")


def test_r_configure_uses_the_pkgconfig_soname(tmp_path):
    _libdir, pc_dir = _stage(tmp_path, "librgpot.so.9")
    makevars = _configure(tmp_path, pc_dir)
    assert "librgpot.so.9" in makevars
    assert "librgpot.so.6" not in makevars


def test_r_configure_reads_the_needed_entry(tmp_path):
    _libdir, pc_dir = _stage(tmp_path, None)
    makevars = _configure(tmp_path, pc_dir)
    assert "librgpot.so.9" in makevars
    assert "librgpot.so.6" not in makevars


def test_julia_open_library_loads_the_needed_soname(tmp_path):
    libdir, pc_dir = _stage(tmp_path, None)
    script = tmp_path / "load.jl"
    script.write_text(
        "using Libdl\n"
        "include(ARGS[1])\n"
        'println(resolve_rgpot(dirname(ENV["GPRIDGE_LIBRARY"]), ENV["GPRIDGE_LIBRARY"]))\n'
        "println(open_library())\n"
    )
    env = _pkg_env(pc_dir)
    env["GPRIDGE_LIBRARY"] = str(libdir / "libgpridge.so")
    out = subprocess.run(
        [_julia(), "--startup-file=no", str(script), str(LIBRARY_JL)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    lines = out.stdout.splitlines()
    assert lines[0].endswith("librgpot.so.9")
    assert lines[1].endswith("libgpridge.so")
