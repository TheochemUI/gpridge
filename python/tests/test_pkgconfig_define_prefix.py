# Copyright (c) gpridge developers
"""9af0ccf5 keeps the header visible under pkg-config --define-prefix.

Before that commit, Meson pkg.generate wrote includedir from prefix.
With --define-prefix, pkg-config sets prefix to the directory two levels
above the pkgconfig directory. On lib/x86_64-linux-gnu/pkgconfig that
directory is lib/, so includedir becomes lib/include and the header that
was installed under include/ is missed. The current file starts includedir
from ${pcfiledir}, and the header is found.
"""

import importlib.util
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "gpridge_pc.py"


def _load():
    spec = importlib.util.spec_from_file_location("gpridge_pc", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _old_meson_pc() -> str:
    # The file pkg.generate wrote before 9af0ccf5. includedir follows prefix.
    return (
        "prefix=/usr/local\n"
        "libdir=${prefix}/lib/x86_64-linux-gnu\n"
        "includedir=${prefix}/include\n"
        "\n"
        "Name: gpridge\n"
        "Description: Gaussian process accelerated saddle searches (C API)\n"
        "Version: 0.0.0\n"
        "Libs: -L${libdir} -lgpridge\n"
        "Cflags: -I${includedir}\n"
    )


def _stage(pc_text: str) -> tuple[Path, Path]:
    tmp = Path(tempfile.mkdtemp())
    prefix = tmp / "usr" / "local"
    libdir = prefix / "lib" / "x86_64-linux-gnu"
    pc_dir = libdir / "pkgconfig"
    header_dir = prefix / "include" / "gpr" / "capi"
    pc_dir.mkdir(parents=True)
    header_dir.mkdir(parents=True)
    (header_dir / "gpridge_c.h").write_text("ok\n")
    (libdir / "libgpridge.so").write_text("ok\n")
    (pc_dir / "gpridge.pc").write_text(pc_text)
    return tmp, pc_dir


def _includedir(pc_dir: Path, pkg_config: str) -> Path:
    env = {
        "PATH": "/usr/bin:/bin",
        "PKG_CONFIG_PATH": str(pc_dir),
        "LANG": "C",
    }
    out = subprocess.run(
        [pkg_config, "--define-prefix", "--variable=includedir", "gpridge"],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()
    return Path(out)


def test_define_prefix_misses_the_header_before_9af0ccf5_and_finds_it_after():
    pkg = shutil.which("pkg-config")
    if not pkg:
        pytest.skip("pkg-config is not on PATH")
    old_root, old_pc = _stage(_old_meson_pc())
    try:
        old_header = _includedir(old_pc, pkg) / "gpr" / "capi" / "gpridge_c.h"
        # The pre-fix file resolves includedir under lib/, so the header is missed.
        assert not old_header.is_file()
    finally:
        shutil.rmtree(old_root)

    module = _load()
    new_root, new_pc = _stage(
        module.render("/usr/local", "lib/x86_64-linux-gnu", "include", "0.0.0", [])
    )
    try:
        new_header = _includedir(new_pc, pkg) / "gpr" / "capi" / "gpridge_c.h"
        assert new_header.is_file()
    finally:
        shutil.rmtree(new_root)
    print(
        "behaviour: define-prefix on lib/x86_64-linux-gnu/pkgconfig "
        "sets prefix to lib, so includedir from prefix misses the header"
    )
    print("before 9af0ccf5: header missing")
    print("after 9af0ccf5: header found")
