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


def main() -> int:
    proc = _run([sys.executable, str(SCRIPT)])
    assert proc.returncode == 2, proc
    proc = _run(
        [sys.executable, str(SCRIPT), "/tmp/gpr_optim_no_such_ira.so", "/tmp/out.so"]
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
    print("test_strip_openblas_needed: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
