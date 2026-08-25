#!/usr/bin/env python3
"""Unit checks for check_openblas_hidden.py (no compile).

nm / readelf failures must fail the gate. A missing nm used to
return a clean dynsym and meson test openblas_cblas_hidden exited 0.
"""

from __future__ import annotations

import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "check_openblas_hidden.py"


def _run(argv: list[str], env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, check=False, capture_output=True, text=True, env=env)


def _write_exec(path: Path, body: str) -> None:
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def test_missing_file() -> None:
    proc = _run([sys.executable, str(SCRIPT), "/tmp/gpr_optim_no_such_binary"])
    assert proc.returncode == 1, proc
    assert "not a file" in proc.stderr


def test_nm_failure_is_not_clean() -> None:
    with tempfile.TemporaryDirectory() as raw:
        bindir = Path(raw)
        _write_exec(
            bindir / "nm",
            "#!/bin/sh\necho 'nm stub fail' >&2\nexit 1\n",
        )
        env = os.environ.copy()
        env["PATH"] = f"{bindir}{os.pathsep}{env.get('PATH', '')}"
        probe = Path(sys.executable)
        proc = _run([sys.executable, str(SCRIPT), str(probe)], env=env)
        assert proc.returncode == 1, proc
        assert "nm -D failed" in proc.stderr, proc.stderr


def test_usage() -> None:
    proc = _run([sys.executable, str(SCRIPT)])
    assert proc.returncode == 2, proc


def main() -> int:
    test_usage()
    test_missing_file()
    test_nm_failure_is_not_clean()
    print("test_check_openblas_hidden: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
