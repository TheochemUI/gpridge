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

from baker_firetasks import (  # noqa: E402
    BAKER_ACQUISITIONS,
    METATOMIC_SO3_POLICIES,
    build_baker24_workflow,
    parse_bool,
    validate_run_id,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass", dest="pass_id", required=True, type=validate_run_id)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--nimages", type=int, default=18)
    ap.add_argument("--np", type=int, default=1)
    ap.add_argument("--wall-seconds", type=int, default=3600)
    ap.add_argument("--labels", nargs="+")
    ap.add_argument("--metatomic-rotations", type=int, default=8)
    ap.add_argument(
        "--metatomic-so3-policy",
        choices=METATOMIC_SO3_POLICIES,
        default="adaptive",
    )
    ap.add_argument("--metatomic-uncertainty", type=float, default=1.0)
    ap.add_argument("--metatomic-deterministic", type=parse_bool, default=False)
    ap.add_argument("--acquisition", choices=BAKER_ACQUISITIONS, default="tpe")
    ap.add_argument("--rho-trust", type=parse_bool, default=True)
    ap.add_argument(
        "--oie-fixed-point-measured-step", type=parse_bool, default=True
    )
    ap.add_argument("--oie-fixed-point-reparam", type=parse_bool, default=True)
    ap.add_argument("--oie-hook-reparam", type=parse_bool, default=True)
    ap.add_argument("--mmf-perturb", type=float, default=0.05)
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
    if os.environ.get("FW_RESET_LPAD", "").lower() in ("1", "true", "yes"):
        lp.reset("", require_password=False)

    wf = build_baker24_workflow(
        pass_id=args.pass_id,
        device=args.device,
        nimages=args.nimages,
        np=args.np,
        wall_seconds=args.wall_seconds,
        labels=args.labels,
        metatomic_rotations=args.metatomic_rotations,
        metatomic_so3_policy=args.metatomic_so3_policy,
        metatomic_uncertainty=args.metatomic_uncertainty,
        metatomic_deterministic=args.metatomic_deterministic,
        acquisition=args.acquisition,
        rho_trust=args.rho_trust,
        fixed_point_measured_step=args.oie_fixed_point_measured_step,
        fixed_point_reparam=args.oie_fixed_point_reparam,
        hook_reparam=args.oie_hook_reparam,
        mmf_perturb=args.mmf_perturb,
    )
    lp.add_wf(wf)
    print(
        f"added workflow name={wf.name} fws={len(wf.fws)} device={args.device} "
        f"nimages={args.nimages} rotations={args.metatomic_rotations} "
        f"so3={args.metatomic_so3_policy} "
        f"uncertainty={args.metatomic_uncertainty} "
        f"deterministic={args.metatomic_deterministic} "
        f"acquisition={args.acquisition} rho_trust={args.rho_trust}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
