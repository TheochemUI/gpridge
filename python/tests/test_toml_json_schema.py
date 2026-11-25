# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers

"""The checked-in TOML JSON Schema must match canonical sources."""

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def test_toml_json_schema_has_no_drift():
    result = subprocess.run(
        [sys.executable, "scripts/gen_toml_json_schema.py", "--check"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
