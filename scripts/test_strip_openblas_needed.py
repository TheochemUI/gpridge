#!/usr/bin/env python3
"""Unit checks for strip_openblas_needed.py (no compile)."""

from __future__ import annotations

import stat
import subprocess
import sys
import tempfile
import shutil
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "strip_openblas_needed.py"


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, check=False, capture_output=True, text=True)


def _writable_copy(src: Path, dst: Path) -> None:
    """Copy an ELF and leave the copy writable.

    shutil.copy2 preserves mode. EESSI's Python is 0444 on CVMFS, so a
    copy of it cannot be opened by patchelf.
    """
    shutil.copy2(src, dst)
    dst.chmod(dst.stat().st_mode | stat.S_IWUSR)


def _exercise(donor: Path, root: Path) -> None:
    root.mkdir(parents=True)
    source, target = root / "source.so", root / "target.so"
    _writable_copy(donor, source)
    assert source.stat().st_mode & stat.S_IWUSR, oct(source.stat().st_mode)
    foreign, runtime = root / "foreign", root / "runtime"
    subprocess.run(
        ["patchelf", "--force-rpath", "--set-rpath", str(foreign), str(source)],
        check=True,
    )
    original = source.read_bytes()
    for needed in (False, True):
        if needed:
            source.chmod(source.stat().st_mode | stat.S_IWUSR)
            subprocess.run(
                ["patchelf", "--add-needed", "libopenblas.so.fixture", str(source)],
                check=True,
            )
            original = source.read_bytes()
        # The build hands the script a CVMFS library, which is mode 0444.
        source.chmod(0o444)
        proc = _run(
            [sys.executable, str(SCRIPT), str(source), str(target), str(runtime)]
        )
        assert proc.returncode == 0, proc
        assert source.read_bytes() == original
        search = _run(["patchelf", "--print-rpath", str(target)])
        assert search.returncode == 0, search
        assert search.stdout.strip() == f"$ORIGIN:{runtime}", search.stdout
        dependencies = _run(["patchelf", "--print-needed", str(target)])
        assert dependencies.returncode == 0, dependencies
        assert "libopenblas" not in dependencies.stdout, dependencies.stdout
    # Outside a conda environment the build passes an empty runtime
    # directory: the copy keeps the donor's run path, after $ORIGIN, as an
    # RPATH and not a RUNPATH.
    proc = _run([sys.executable, str(SCRIPT), str(source), str(target), ""])
    assert proc.returncode == 0, proc
    search = _run(["patchelf", "--print-rpath", str(target)])
    assert search.stdout.strip() == f"$ORIGIN:{foreign}", search.stdout
    dynamic = _run(["readelf", "-d", str(target)])
    assert "(RPATH)" in dynamic.stdout and "(RUNPATH)" not in dynamic.stdout, (
        dynamic.stdout
    )


def _exercise_blas_alias_and_rsp(donor: Path, root: Path) -> None:
    """Drop libblas.so.3/liblapack.so.3 when they symlink to libopenblas*."""
    root.mkdir(parents=True)
    env_lib = root / "env_lib"
    env_lib.mkdir()
    fake_ob = env_lib / "libopenblasp-r0.3.33.so"
    fake_ob.write_bytes(b"")
    (env_lib / "libblas.so.3").symlink_to(fake_ob.name)
    (env_lib / "liblapack.so.3").symlink_to(fake_ob.name)
    # Non-OpenBLAS alias (e.g. FlexiBLAS) must NOT be stripped.
    fake_fb = env_lib / "libflexiblas.so.3"
    fake_fb.write_bytes(b"")
    (env_lib / "libcblas.so.3").symlink_to(fake_fb.name)

    source, target = root / "libscalapack.so", root / "stripped.so"
    _writable_copy(donor, source)
    subprocess.run(
        [
            "patchelf",
            "--add-needed",
            "libblas.so.3",
            "--add-needed",
            "liblapack.so.3",
            "--add-needed",
            "libcblas.so.3",
            str(source),
        ],
        check=True,
    )
    proc = _run(
        [sys.executable, str(SCRIPT), str(source), str(target), str(env_lib)]
    )
    assert proc.returncode == 0, proc
    deps = _run(["patchelf", "--print-needed", str(target)])
    assert deps.returncode == 0, deps
    needed = set(deps.stdout.split())
    assert "libblas.so.3" not in needed, needed
    assert "liblapack.so.3" not in needed, needed
    assert "libcblas.so.3" in needed, needed


def main() -> int:
    proc = _run([sys.executable, str(SCRIPT)])
    assert proc.returncode == 2, proc
    proc = _run(
        [sys.executable, str(SCRIPT), "--archive", "/tmp/a.a", "/tmp/x.so", "/tmp/y.so"]
    )
    assert proc.returncode == 2, proc
    proc = _run(
        [sys.executable, str(SCRIPT), "/tmp/gpridge_no_such_ira.so", "/tmp/out.so"]
    )
    assert proc.returncode == 1, proc
    assert "not a file" in proc.stderr
    python = Path(sys.executable).resolve()
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        _exercise(python, root / "writable")
        readonly = root / "readonly-donor"
        shutil.copy2(python, readonly)
        readonly.chmod(0o444)
        assert not readonly.stat().st_mode & stat.S_IWUSR
        _exercise(readonly, root / "readonly")
        _exercise_blas_alias_and_rsp(python, root / "alias")
    print("test_strip_openblas_needed: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
