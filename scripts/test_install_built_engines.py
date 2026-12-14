#!/usr/bin/env python3
"""Unit checks for install_built_engines.py (no compile)."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "install_built_engines.py"


def _run(argv, env=None):
    return subprocess.run(argv, check=False, capture_output=True, text=True, env=env)


def _donor(path: Path, run_path: str) -> None:
    """A writable ELF copy of the interpreter with the given RPATH."""
    shutil.copy2(Path(sys.executable).resolve(), path)
    path.chmod(path.stat().st_mode | stat.S_IWUSR)
    subprocess.run(["patchelf", "--set-rpath", run_path, str(path)], check=True)


def main() -> int:
    sys.path.insert(0, str(SCRIPT.parent))
    from install_built_engines import installed_run_path

    trees = ("/build", "/src")
    assert (
        installed_run_path("/build/sub:/opt/torch/lib:/src/x:rel:/opt/torch/lib", trees)
        == "$ORIGIN:/opt/torch/lib"
    )
    assert installed_run_path("", trees, "$ORIGIN/../lib") == "$ORIGIN/../lib"
    if shutil.which("patchelf") is None or shutil.which("readelf") is None:
        print("test_install_built_engines: no patchelf; relocation not exercised")
        return 0
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        build, source, prefix = root / "build", root / "source", root / "prefix"
        uma = build / "subprojects/rgpot/CppCore/rgpot/UmaPot"
        engines = build / "subprojects/rgpot/engines/lj"
        for d in (uma, engines, source, prefix):
            d.mkdir(parents=True)
        outside = root / "torch/lib"
        outside.mkdir(parents=True)
        _donor(uma / "libuma_engine.so", f"{build}/subprojects/rgpot:{outside}")
        _donor(engines / "liblj_engine.so", f"{source}/x:{outside}")
        _donor(engines.parent / "rgpot-lj", f"{build}/subprojects/rgpot")
        env = dict(
            os.environ,
            MESON_INSTALL_DESTDIR_PREFIX=str(prefix),
            MESON_BUILD_ROOT=str(build),
            MESON_SOURCE_ROOT=str(source),
        )
        env.pop("MESON_INSTALL_DRY_RUN", None)
        proc = _run([sys.executable, str(SCRIPT), "lib", "bin"], env)
        assert proc.returncode == 0, proc
        for name, want in (
            ("lib/libuma_engine.so", f"$ORIGIN:{outside}"),
            ("lib/liblj_engine.so", f"$ORIGIN:{outside}"),
            ("bin/rgpot-lj", "$ORIGIN/../lib"),
        ):
            target = prefix / name
            assert target.is_file(), name
            got = _run(["patchelf", "--print-rpath", str(target)]).stdout.strip()
            assert got == want, (name, got)
            dynamic = _run(["readelf", "-d", str(target)]).stdout
            assert "(RPATH)" in dynamic and "(RUNPATH)" not in dynamic, (name, dynamic)
    _check_anchor_rgpot_capnp()
    print("test_install_built_engines: ok")


def _check_anchor_rgpot_capnp() -> None:
    import install_built_engines as engines

    capnp = "/opt/capnp/lib"
    engines.capnp_rpc_dir = lambda binary: capnp
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        built = root / "build/subprojects/rgpot/CppCore/librgpot.so"
        built.parent.mkdir(parents=True)
        built.touch()
        libdir = root / "lib"
        libdir.mkdir()
        lone, extra = libdir / "librgpot.so.11", libdir / "librgpot.so.12"
        _donor(lone, "$ORIGIN")
        _donor(extra, "$ORIGIN:/opt/other/lib")

        def rpaths() -> list[str]:
            return [
                _run(["patchelf", "--print-rpath", str(p)]).stdout.strip()
                for p in (lone, extra)
            ]

        os.environ["MESON_INSTALL_DRY_RUN"] = "1"
        try:
            engines.anchor_rgpot_capnp(str(libdir), str(root / "build"))
        finally:
            del os.environ["MESON_INSTALL_DRY_RUN"]
        assert rpaths() == ["$ORIGIN", "$ORIGIN:/opt/other/lib"], rpaths()
        want = [f"$ORIGIN:{capnp}", f"$ORIGIN:/opt/other/lib:{capnp}"]
        engines.anchor_rgpot_capnp(str(libdir), str(root / "build"))
        assert rpaths() == want, rpaths()
        engines.anchor_rgpot_capnp(str(libdir), str(root / "build"))
        assert rpaths() == want, rpaths()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
