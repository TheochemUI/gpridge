#!/usr/bin/env python3
"""Add Baker-24 GP-OCI-OIE workflow(s) to the FireWorks LaunchPad."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Allow running without install: repo/bench/fireworks/scripts on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fireworks import LaunchPad  # noqa: E402

from baker_firetasks import build_baker24_workflow  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass", dest="pass_id", default="pass1", choices=("pass1", "pass2"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--nimages", type=int, default=18)
    ap.add_argument("--np", type=int, default=1)
    ap.add_argument("--wall-seconds", type=int, default=3600)
    ap.add_argument("--launchpad", type=Path, default=None)
    args = ap.parse_args()

    if args.launchpad:
        lp_path = args.launchpad
    else:
        # Prefer explicit repo config over cwd/auto_load (avoids empty DB / wrong host).
        repo = Path(__file__).resolve().parents[3]
        default_lp = repo / "bench/fireworks/config/my_launchpad.yaml"
        lp_path = Path(os.environ.get("FW_LAUNCHPAD", str(default_lp)))
    lp = LaunchPad.from_file(str(lp_path))
    # Ensure id counters exist (podman Mongo after dropDatabase).
    try:
        lp.reset("", require_password=False)
    except Exception:
        pass

    wf = build_baker24_workflow(
        pass_id=args.pass_id,
        device=args.device,
        nimages=args.nimages,
        np=args.np,
        wall_seconds=args.wall_seconds,
    )
    lp.add_wf(wf)
    print(f"added workflow name={wf.name} fws={len(wf.fws)} device={args.device} nimages={args.nimages}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
