#!/usr/bin/env python3
"""Compatibility entry point for the native campaign in gpr_optim_repro."""

import os
from pathlib import Path
import runpy

SOURCE = Path(__file__).resolve().parents[2]
REPRO = Path(os.environ.get("GPR_REPRO_ROOT", SOURCE.parent / "gpr_optim_repro"))
os.environ.setdefault("GPR_SOURCE_ROOT", str(SOURCE))
RUNNER = REPRO / "umaRuns/workflow/scripts/run_native_case.py"
if not RUNNER.is_file():
    raise SystemExit(
        "Set GPR_REPRO_ROOT to the gpr_optim_repro checkout containing the native campaign"
    )
if __name__ == "__main__":
    runpy.run_path(str(RUNNER), run_name="__main__")
