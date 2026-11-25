#!/usr/bin/env python3
"""Check that C API shutdown callbacks can touch handle guards safely."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()

    source = Path(args.source).read_text()
    if "static LiveHandles* handles = new LiveHandles();" not in source:
        raise RuntimeError("the C API handle registry must outlive shutdown")

    with tempfile.TemporaryDirectory(prefix="gpr-capi-shutdown-") as temporary:
        marker = Path(temporary) / "marker.txt"
        preload_parts = []
        sanitizer = os.environ.get("GPR_SANITIZER_PRELOAD", "")
        if sanitizer:
            preload_parts.append(sanitizer)
        preload_parts.append(args.probe)
        if os.environ.get("LD_PRELOAD"):
            preload_parts.append(os.environ["LD_PRELOAD"])
        env = os.environ.copy()
        env["LD_PRELOAD"] = ":".join(preload_parts)
        env["GPR_TEST_CAPI_SHUTDOWN_MARKER"] = str(marker)
        result = subprocess.run(
            ["env", "true"], capture_output=True, text=True, env=env, timeout=20
        )
        if result.returncode != 0:
            raise RuntimeError(f"probe process exited {result.returncode}")
        if not marker.exists():
            raise RuntimeError("shutdown marker was not written")
        if marker.read_text() != "ok\n":
            raise RuntimeError(f"unexpected shutdown marker: {marker.read_text()!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
