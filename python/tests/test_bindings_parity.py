# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Machine-checked C API bindings parity test so drift fails CI."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_checker():
    spec = importlib.util.spec_from_file_location(
        "check_bindings_parity", ROOT / "scripts" / "check_bindings_parity.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_bindings_parity_against_c_header():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_bindings_parity.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr


def test_parity_checker_names_binding_and_missing_symbol_on_drift():
    mod = _load_checker()
    spec = mod.parse_c_header()
    spec["functions"].append("gpr_model_train_and_calibrate_checked")
    spec["enums"]["gpr_dimer_stop_t"].append(("GPR_DIMER_STOP_WALL_CLOCK_LIMIT", 13))
    spec["structs"]["gpr_dimer_report_t"].append("wall_clock_seconds")

    payload, rc = mod.run_all(spec)
    assert rc == 1
    for binding in ("cpp", "fortran", "rust", "r", "julia", "python"):
        info = payload["bindings"][binding]
        assert info["ok"] is False
        joined = "\n".join(info["errors"])
        assert f"{binding}:" in joined
        assert "gpr_model_train_and_calibrate_checked" in joined
        if binding != "rust":
            assert "GPR_DIMER_STOP_WALL_CLOCK_LIMIT" in joined
        if binding in ("fortran", "r", "julia"):
            assert "wall_clock_seconds" in joined
