#!/usr/bin/env python3
"""Unit checks for strip_openblas_needed.py (no compile)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import shutil
import stat
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "strip_openblas_needed.py"


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, check=False, capture_output=True, text=True)


def main() -> int:
    proc = _run([sys.executable, str(SCRIPT)])
    assert proc.returncode == 2, proc
    proc = _run(
        [sys.executable, str(SCRIPT), "/tmp/gpr_optim_no_such_ira.so", "/tmp/out.so"]
    )
    assert proc.returncode == 1, proc
    assert "not a file" in proc.stderr
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source, target = root / "source.so", root / "target.so"
        shutil.copy2(Path(sys.executable).resolve(), source)
        source.chmod(source.stat().st_mode | stat.S_IWUSR)
        foreign, runtime = root / "foreign", root / "runtime"
        subprocess.run(
            ["patchelf", "--force-rpath", "--set-rpath", str(foreign), str(source)],
            check=True,
        )
        original = source.read_bytes()
        for needed in (False, True):
            if needed:
                subprocess.run(
                    ["patchelf", "--add-needed", "libopenblas.so.fixture", str(source)],
                    check=True,
                )
                original = source.read_bytes()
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
    print("test_strip_openblas_needed: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
