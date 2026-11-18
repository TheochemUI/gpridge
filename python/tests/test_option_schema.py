# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers

"""The checked-in public option catalogue must match the canonical schema."""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def test_option_schema_has_no_drift():
    result = subprocess.run(
        [sys.executable, "scripts/check_option_schema.py"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
