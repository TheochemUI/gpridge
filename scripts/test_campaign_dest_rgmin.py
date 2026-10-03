#!/usr/bin/env python3
"""Lock campaign meson setups to dest -Duse_rgmin=enabled.

The INLA dest Newton/RFO finder is a no-op unless gprd/gprn actually
link dest. A Terra GPU setup or ScaLAPACK --wipe that omits the flag
leaves the in-tree BFGS arm (gpr_optim-w486).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEEDLE = "-Duse_rgmin=enabled"
FILES = (
    "bench/fireworks/scripts/terra_build_gpu_gprn.sh",
    "bench/fireworks/scripts/terra_setup.sh",
    "scripts/bench_scalapack_real_scaling.sh",
    "scripts/bench_scalapack_real_omp.sh",
    "scripts/bench_scalapack_real_mim.sh",
    "scripts/elja_build_scalapack_real.sbatch",
    "bench/terra/build_gate_53b5.sbatch",
    "bench/terra/build_tip.sbatch",
    "scripts/setup_gprn_external.sh",
    "pixi.toml",
)


def main() -> int:
    missing: list[str] = []
    for rel in FILES:
        path = ROOT / rel
        if not path.is_file():
            missing.append(f"{rel}: missing file")
            continue
        if NEEDLE not in path.read_text():
            missing.append(f"{rel}: no {NEEDLE}")
    setup = ROOT / "bench/fireworks/scripts/terra_setup.sh"
    setup_text = setup.read_text()
    if 'opts.get("use_rgmin") == "enabled"' not in setup_text:
        missing.append("terra_setup.sh: no use_rgmin intro-buildoptions assert")
    gpu = ROOT / "bench/fireworks/scripts/terra_build_gpu_gprn.sh"
    if 'opts.get("use_rgmin") == "enabled"' not in gpu.read_text():
        missing.append(
            "terra_build_gpu_gprn.sh: no use_rgmin intro-buildoptions assert"
        )
    if missing:
        print("campaign dest use_rgmin lock failed:", file=sys.stderr)
        for line in missing:
            print(f"  {line}", file=sys.stderr)
        return 1
    print("test_campaign_dest_rgmin: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
