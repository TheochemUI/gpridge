"""Run one minted eOn baseline cell and parse results.dat to run.json.

Usage:
  python run_eon_cell.py --run-dir <dir> --eonclient <path> \
      [--lib-dirs <colon list for LD_LIBRARY_PATH>] --json <out.json>

The record mirrors the campaign fields the scorers join on: rc,
converged, calls (total accurate force calls), wall_s, barrier_eV
(NEB: max relative image energy; dimer: saddle minus reactant energy).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path


def parse_results(path: Path) -> dict:
    out: dict = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        value, key = parts
        out[key.strip()] = value.strip()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--eonclient", required=True)
    ap.add_argument("--lib-dirs", default="")
    ap.add_argument("--json", required=True)
    ap.add_argument("--timeout", type=float, default=43200.0)
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    env = dict(os.environ)
    if args.lib_dirs:
        env["LD_LIBRARY_PATH"] = args.lib_dirs + ":" + env.get("LD_LIBRARY_PATH", "")
    env.setdefault("OMP_NUM_THREADS", "1")

    start = time.monotonic()
    out_path = run_dir / "eon.out"
    with open(out_path, "w") as log:
        try:
            proc = subprocess.run(
                [args.eonclient],
                cwd=run_dir,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
            )
            rc = proc.returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            rc, timed_out = -1, True
    wall = time.monotonic() - start

    results = parse_results(run_dir / "results.dat")
    job = results.get("job_type", "")
    term = results.get("termination_reason")
    term_text = results.get("termination_reason_text", "")
    calls = results.get("total_force_calls")

    barrier = None
    converged = False
    if "force_calls_neb" in results:
        job = job or "nudged_elastic_band"
        # NEB image energies are already relative to image 0.
        rel = [
            float(v)
            for k, v in results.items()
            if k.startswith("image") and k.endswith("_energy")
        ]
        if rel:
            barrier = max(rel)
        converged = rc == 0 and term == "0"
    elif "force_calls_saddle" in results:
        job = job or "saddle_search"
        saddle = results.get("potential_energy_saddle")
        reactant = results.get("potential_energy_reactant")
        if saddle is not None and reactant is not None:
            barrier = float(saddle) - float(reactant)
        converged = rc == 0 and term == "0"

    record = {
        "run_dir": str(run_dir),
        "job": job,
        "rc": rc,
        "timed_out": timed_out,
        "converged": bool(converged),
        "termination_reason": term,
        "termination_reason_text": term_text,
        "calls": int(calls) if calls is not None else None,
        "wall_s": round(wall, 3),
        "barrier_eV": barrier,
        "final_eigenvalue": (
            float(results["final_eigenvalue"])
            if "final_eigenvalue" in results
            else None
        ),
    }
    Path(args.json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.json).write_text(json.dumps(record, indent=1))
    print(json.dumps(record))


if __name__ == "__main__":
    main()
