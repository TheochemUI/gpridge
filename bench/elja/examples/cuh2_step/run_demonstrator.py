#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26", "ase>=3.22"]
# ///
"""CuH2-step GP-dimer failure-mode demonstrator (Stage 1, bzat).

Drives the C++ AtomicDimer through the Python bindings on the Cu(211)
single-H step-descent geometry, using the EAM cuh2 ForceFn via ctypes
(c_force_eam) -- this bypasses the gprd/eon C++ CuH2 wrappers, which collide
/ stub on single-H. A reduced actdist_fro makes the active Cu set a local
subset that changes as the H crosses the step; the AtomicDimer active-frozen-
set counters (get_active_set_change_count / get_active_frozen_count) measure
the bloat / stale-history stressor. Reference barrier (gprn non-GP CI-NEB):
0.0216 eV forward.

Requires the python-enabled bindings build (-Dwith_python=true). Point
PYTHONPATH at the build dir's python/ and the example dir, e.g.:
  PYTHONPATH=build-python/python:bench/elja/examples/cuh2_step \
    uv run --script bench/elja/examples/cuh2_step/run_demonstrator.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ase import Atoms

from cuh2_potential import CuH2Potential, _read_con

from gpr_optim._core import (
    AtomicDimer,
    Observation,
    PotentialWrapper,
    initialize_atoms_config,
)
from gpr_optim._adapters import atoms_config_from_ase


def dimer_params(actdist_fro: int) -> dict:
    """Dimer parameters mirroring main.cpp's gprd --pos defaults."""
    return {
        "dimer_sep": 0.01,
        "method_rot": "LBFGS_alg",
        "method_trans": "LBFGS_alg",
        "param_trans": np.array([0.1, 0.05]),
        "T_dimer": 0.1,
        "T_anglerot_init": 0.0873,
        "T_anglerot_gp": 0.01,
        "initrot_nogp": 1,  # true-potential initial rotations (stable cold start)
        "num_iter_initrot": 6,
        "num_iter_rot_gp": 10,
        "divisor_T_dimer_gp": 10,
        "disp_max": 0.1,  # conservative trust step
        "ratio_at_limit": 0.6666666666666667,
        "num_bigiter": 300,
        "num_iter": 200,
        "islarge_num_iter": 2,
        "eval_image1": 0,
        "gp_sigma2": 1e-5,
        "jitter_sigma2": 1e-4,
        "sigma2": 1e-7,
        "magnSigma2": 0.0,
        "constSigma2": 0.0,
        "prior_mu": 0,
        "prior_nu": 20,
        "prior_s2": 1,
        "optimization_alg": "SCG_opt",
        "max_iter": 400,
        "tolerance_func": 1e-3,
        "tolerance_sol": 1e-3,
        "lambda_limit": 1e16,
        "lambda": 100.0,
        "actdist_fro": int(actdist_fro),
        "i_dist": 0,
        "i_run": 0,
        "dist_sp": np.array([0.02, 0.0, 0.0, 0.0]),
        "report_level": 1,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode", default="auto",
        help="active-frozen-set policy: 'auto' (radius-seeded nearest-neighbour, "
             "the default), 'monotonic' (radius add-only), 'evict' (non-monotonic "
             "radius window), or 'nnN' / 'nn:N' (explicit fixed-N, e.g. nn11)")
    args = ap.parse_args()
    mode = args.mode
    nn = 0
    evict = False
    nn_auto = False
    if mode == "auto":
        nn_auto = True
    elif mode.startswith("nn"):
        nn = int(mode[2:].lstrip(":"))
    elif mode == "evict":
        evict = True
    elif mode != "monotonic":
        ap.error(f"unknown --mode {mode!r}")

    here = Path(__file__).resolve().parent
    inp = here / "inputs"
    # Start the dimer AT the saddle guess (H at the step edge), not a relaxed
    # minimum -- at a minimum the force is ~0 and the dimer declares immediate
    # convergence. The Cu positions are identical across the .con files.
    pos, n_cu, n_h, box = _read_con(inp / "saddle_guess.con")
    pos_i, _, _, _ = _read_con(inp / "initial_relaxed.con")
    pos_f, _, _, _ = _read_con(inp / "final_relaxed.con")

    numbers = [29] * n_cu + [1] * n_h
    atoms = Atoms(numbers=numbers, positions=pos, cell=list(box),
                  pbc=[True, True, False])
    frozen = list(range(n_cu))  # all Cu frozen; the single H moves

    pot = CuH2Potential(n_cu, n_h, box=tuple(box))

    def force_cb(positions, atomic_numbers, forces, box_arr):
        positions = np.asarray(positions, dtype=np.float64)
        atomic_numbers = np.asarray(atomic_numbers)
        # The EAM (natms=[n_cu, n_h]) needs Cu-first ordering; the dimer's
        # atom order is not guaranteed Cu-first. Reorder by species, then
        # scatter forces back to the caller's order.
        order = np.concatenate([np.where(atomic_numbers == 29)[0],
                                np.where(atomic_numbers == 1)[0]])
        U, F_ord = pot.energy_forces(positions[order])
        F = np.empty_like(F_ord)
        F[order] = F_ord
        forces[:] = F
        return float(U)

    n_atoms = n_cu + n_h
    cfg = atoms_config_from_ase(atoms, frozen_indices=frozen)
    # Type indices follow main.cpp: H -> 0, Cu -> 1 (n_atom_types = 2).
    atom_types = np.array([1] * n_cu + [0] * n_h, dtype=np.int32)
    # activateFrozenAtoms treats every position in R as a moving atom, so pass
    # ONLY the moving H -- else every Cu activates every other Cu (all 216).
    r_init = pos[n_cu:].reshape(1, -1).astype(np.float64)
    actdist = 5.0
    # Active-frozen-set policy as config on the AtomsConfiguration, read by
    # activateFrozenAtoms (no environment variables); must be set before
    # initialize_atoms_config, which performs the first activation.
    cfg.evict_frozen = evict
    cfg.nn_frozen = nn
    cfg.nn_auto = nn_auto
    initialize_atoms_config(cfg, atom_types, r_init, actdist, 2)
    if nn_auto:  # report the radius-seeded N that initialize_atoms_config set
        mode = f"auto(nn{cfg.nn_frozen})"

    params = dimer_params(actdist_fro=int(actdist))
    # The dimer's PBC cell must match the Cu(211) slab, not the default flat
    # CuH2 cell; pass it as a 3x3 (orthogonal) matrix.
    params["cell_dimensions"] = np.diag(box).astype(np.float64)

    # The dimer Observation/orient dimension is the MOVING atoms only (the H);
    # updateConf() overlays them onto the frozen atoms to build the full
    # geometry. Passing the full geometry makes it read Cu0 as the moving atom.
    n_mov = n_h
    init_obs = Observation()
    init_obs.R = np.zeros((0, 3 * n_mov), dtype=np.float64)
    init_obs.E = np.zeros((0, 1), dtype=np.float64)
    init_obs.G = np.zeros((0, 3 * n_mov), dtype=np.float64)

    init_middle = Observation()
    init_middle.R = pos[n_cu:].reshape(1, -1).astype(np.float64)  # moving H only
    init_middle.E = np.zeros((0, 1), dtype=np.float64)
    init_middle.G = np.zeros((0, 3 * n_mov), dtype=np.float64)

    # Min-mode guess: the reaction direction initial->final (moving-atom dim).
    d = pos_f[-1] - pos_i[-1]
    nrm = np.linalg.norm(d)
    d = d / nrm if nrm > 1e-12 else np.array([0.0, 0.0, -1.0])
    orient_flat = d.reshape(1, -1).astype(np.float64)

    dimer = AtomicDimer()
    dimer.set_profile_dimer_times(True)
    dimer.initialize(params, init_obs, init_middle, orient_flat, cfg)
    dimer.execute(PotentialWrapper(force_cb))

    result = {
        "active_set_mode": mode,
        "converged": bool(dimer.get_converged()),
        "final_energy_eV": float(dimer.get_final_energy()),
        "total_force_calls": int(dimer.get_total_force_calls()),
        "outer_iterations": int(dimer.get_iterations()),
        "active_set_changes": int(dimer.get_active_set_change_count()),
        "final_active_frozen": int(dimer.get_active_frozen_count()),
        "reference_barrier_eV": 0.0216,
    }
    (here / "results").mkdir(exist_ok=True)
    (here / "results" / f"demonstrator_{mode}.json").write_text(
        json.dumps(result, indent=2) + "\n")
    print(f"CuH2-step demonstrator result (mode={mode}):")
    for k, v in result.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
