#!/usr/bin/env python3
"""Unit checks for strip_openblas_needed.py (no compile)."""

from __future__ import annotations

import subprocess
import sys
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
    print("test_strip_openblas_needed: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
