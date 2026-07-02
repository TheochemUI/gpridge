#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "scipy>=1.11"]
# ///
"""Reference barrier for the CuH2-step single-H diffusion.

Two stages:
  1. Relax the moving H at the initial and final sites (the only moving DOF)
     against the EAM cuh2 ForceFn, so the barrier is measured between true
     local minima. Writes relaxed inputs/{initial,final}_relaxed.con.
  2. Emit (and optionally run) the self-contained SOTA reference: the repo's
     non-GP climbing-image NEB
       gprn --reactant initial_relaxed.con --product final_relaxed.con \
            --nebmode standard --climbing-image --potential cuh2 --nimages N
     and parse the barrier. eonclient (conda-forge `eon`) is the documented
     independent cross-check.

Stage 1 (relaxation + barrier estimate) runs anywhere with libfortcuh2.so.
Stage 2 (gprn) runs where gprn is built (cosmolab); pass --gprn <path> to run
it, else the command is printed.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from cuh2_potential import CuH2Potential, _read_con


def relax_h(pot: CuH2Potential, pos: np.ndarray) -> tuple[np.ndarray, float]:
    """Minimise the single moving H (last atom); Cu frozen."""
    pos = pos.copy()
    h0 = pos[-1].copy()

    def f(h: np.ndarray) -> tuple[float, np.ndarray]:
        pos[-1] = h
        U, F = pot.energy_forces(pos)
        return U, -F[-1]  # gradient = -force on H

    res = minimize(
        lambda h: f(h)[0],
        h0,
        jac=lambda h: f(h)[1],
        method="L-BFGS-B",
        options={"gtol": 1e-5, "maxiter": 500},
    )
    pos[-1] = res.x
    return pos, float(res.fun)


def write_con_from(template: Path, out: Path, pos: np.ndarray) -> None:
    """Rewrite a .con's coordinates from `pos` (same atom order/header)."""
    lines = template.read_text().splitlines()
    ci = 0
    new = []
    for ln in lines:
        toks = ln.split()
        is_coord = False
        if len(toks) >= 5:
            try:
                float(toks[0])
                float(toks[1])
                float(toks[2])
                int(toks[3])
                int(toks[4])
                is_coord = True
            except ValueError:
                is_coord = False
        if is_coord:
            x, y, z = pos[ci]
            new.append(f"  {x:.14f}   {y:.14f}   {z:.14f} {toks[3]}    {toks[4]}")
            ci += 1
        else:
            new.append(ln)
    out.write_text("\n".join(new) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=None, help="libfortcuh2.so path")
    ap.add_argument("--nimages", type=int, default=9)
    ap.add_argument(
        "--gprn", default=None, help="path to the gprn binary; if set, run the NEB"
    )
    ap.add_argument("--converged-force", type=float, default=0.01)
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    inp = here / "inputs"
    ref = here / "reference"
    ref.mkdir(exist_ok=True)

    pos_i, n_cu, n_h, box = _read_con(inp / "initial.con")
    pos_f, _, _, _ = _read_con(inp / "final.con")
    pos_s, _, _, _ = _read_con(inp / "saddle_guess.con")
    pot = CuH2Potential(n_cu, n_h, lib=args.lib, box=tuple(box))

    pos_i_r, e_i = relax_h(pot, pos_i)
    pos_f_r, e_f = relax_h(pot, pos_f)
    e_s, _ = pot.energy_forces(pos_s)  # unrelaxed saddle guess

    write_con_from(inp / "initial.con", inp / "initial_relaxed.con", pos_i_r)
    write_con_from(inp / "final.con", inp / "final_relaxed.con", pos_f_r)

    est = {
        "relaxed_initial_eV": e_i,
        "relaxed_final_eV": e_f,
        "saddle_guess_eV": e_s,
        "barrier_estimate_eV": e_s - e_i,
        "reaction_energy_eV": e_f - e_i,
        "h_initial_relaxed": pos_i_r[-1].tolist(),
        "h_final_relaxed": pos_f_r[-1].tolist(),
    }
    print("Endpoint relaxation (EAM cuh2):")
    print(f"  initial (relaxed): {e_i:.6f} eV  H={pos_i_r[-1]}")
    print(f"  final   (relaxed): {e_f:.6f} eV  H={pos_f_r[-1]}")
    print(f"  saddle-guess (unrelaxed): {e_s:.6f} eV")
    print(
        f"  barrier estimate (guess-initial): {e_s - e_i:.4f} eV"
        f"   reaction energy: {e_f - e_i:.4f} eV"
    )

    neb_cmd = [
        args.gprn or "gprn",
        "--reactant",
        str(inp / "initial_relaxed.con"),
        "--product",
        str(inp / "final_relaxed.con"),
        "--nebmode",
        "standard",
        "--climbing-image",
        "true",
        "--potential",
        "cuh2",
        "--nimages",
        str(args.nimages),
        "--converged-force",
        str(args.converged_force),
    ]
    print("\nSOTA reference (repo non-GP CI-NEB):")
    print("  " + " ".join(neb_cmd))
    barrier_neb = None
    if args.gprn:
        out = subprocess.run(neb_cmd, capture_output=True, text=True)
        (ref / "neb_stdout.log").write_text(out.stdout + out.stderr)
        for ln in (out.stdout + out.stderr).splitlines():
            low = ln.lower()
            if "barrier" in low:
                for t in ln.replace("=", " ").split():
                    try:
                        barrier_neb = float(t)
                    except ValueError:
                        pass
        print(f"  NEB barrier: {barrier_neb} eV (see reference/neb_stdout.log)")

    est["neb_barrier_eV"] = barrier_neb
    est["nimages"] = args.nimages
    (ref / "barrier.json").write_text(json.dumps(est, indent=2) + "\n")
    print(f"\nwrote {ref / 'barrier.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
