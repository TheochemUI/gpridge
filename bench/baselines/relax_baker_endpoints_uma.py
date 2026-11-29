#!/usr/bin/env python3
"""Relax the Baker endpoint pairs on the evaluated surface.

A barrier is only a barrier with respect to stationary endpoints. The
pinned Baker geometries are stationary on the surface they were derived
on, not on a machine-learned potential, and four of the 24 reactions
converge below an endpoint when a saddle search is run against them: the
located point is then not the transition state for that reaction and its
call count prices nothing.

Every pair is relaxed, not only the failing four, because near-stationary
is still not stationary and a board should carry one convention. The
pinned geometries stay untouched as the provenance input; the output is
a derived artifact and the manifest records what produced it.

Usage::

  python relax_baker_endpoints_uma.py \\
      --baker-dir bench_data/baker/endpoints \\
      --out-dir bench_data/baker/endpoints-uma \\
      --model uma-s-1p1 --task omol --fmax 0.0514221
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

# Charge and spin per Baker label, matching the parity-validated table of
# the campaign materializer (bench/determinism/uma_baker_birkholz.json
# carries the same values). A wrong multiplicity is not
# a slow relaxation, it is a different surface.
BAKER_CHARGE_SPIN = {
    "04_ch3o": (0, 2),
    "05_cyclopropyl": (0, 2),
    "08_formyloxyethyl": (0, 2),
    "16_h2po4_anion": (-1, 1),
    "20_hconh3_cation": (1, 1),
}
DEFAULT_CHARGE_SPIN = (0, 1)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def kabsch_rmsd(p_in, q_in) -> float:
    """RMSD after optimal translation and rotation, in Angstrom.

    A relaxation is only a refinement of the same structure if it stays
    in the basin it started in. Rigid-body motion is not a change of
    structure, so it is removed before the comparison; what survives is
    the internal rearrangement.
    """
    import numpy as np

    p = np.asarray(p_in, dtype=float)
    q = np.asarray(q_in, dtype=float)
    if p.shape != q.shape:
        raise ValueError("geometry shape mismatch")
    p = p - p.mean(axis=0)
    q = q - q.mean(axis=0)
    v, s_, w = np.linalg.svd(p.T @ q)
    # A negative determinant would be a reflection, which is a different
    # molecule for a chiral centre, not a rotation of the same one.
    if (np.linalg.det(v) * np.linalg.det(w)) < 0.0:
        v[:, -1] = -v[:, -1]
    rot = v @ w
    diff = p @ rot - q
    return float(np.sqrt((diff**2).sum() / len(p)))


def counting_calculator(base):
    """Wrap a calculator so the relaxation reports real PES calls."""
    from ase.calculators.calculator import Calculator, all_changes

    class Counting(Calculator):
        implemented_properties = list(base.implemented_properties)

        def __init__(self):
            super().__init__()
            self.n_calls = 0

        def calculate(
            self, atoms=None, properties=("energy",), system_changes=all_changes
        ):
            super().calculate(atoms, properties, system_changes)
            self.n_calls += 1
            base.calculate(atoms, properties, system_changes)
            self.results = dict(base.results)

    return Counting()


def uma_calculator(model: str, task: str):
    """Charge and multiplicity ride on atoms.info, not on the calculator."""
    import torch
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = pretrained_mlip.get_predict_unit(model, device=dev)
    return FAIRChemCalculator(predictor, task_name=task)


def relax_rgmin(atoms, fmax: float, steps: int) -> tuple[int, str]:
    """One rgmin L-BFGS call. gtol=fmax is sufficient for ||g||_inf <= fmax."""
    import numpy as np
    from rgmin_lbfgs import minimize

    pos = atoms.get_positions().reshape(-1).astype(float)

    def energy_and_grad(w):
        atoms.set_positions(np.asarray(w).reshape(-1, 3))
        e = float(atoms.get_potential_energy())
        g = -atoms.get_forces().reshape(-1)
        return e, g

    report = minimize(pos, energy_and_grad, maxiter=steps, gtol=fmax, memory=20)
    atoms.set_positions(pos.reshape(-1, 3))
    return int(report["steps"]), "rgmin.LBFGS"


def _con_io():
    import importlib

    here = Path(__file__).resolve()
    for parent in here.parents:
        nested = parent / "scripts" / "con_io.py"
        if nested.is_file():
            folder = str(nested.parent)
            if folder not in sys.path:
                sys.path.insert(0, folder)
            break
    else:
        raise ImportError("scripts/con_io.py was not found")
    return importlib.import_module("con_io")


def relax_one(
    con_in: Path,
    con_out: Path,
    model: str,
    task: str,
    charge: int,
    spin: int,
    fmax: float,
    steps: int,
    minimizer: str = "rgmin",
) -> dict:
    from ase.optimize import LBFGS

    io = _con_io()
    atoms = io.read_structure(con_in)
    # A wrong multiplicity is a different surface, so the parity check
    # runs before any force is evaluated.
    try:
        from rgpycrumbs.uma import validate_spin

        validate_spin(atoms.get_atomic_numbers(), charge=charge, spin=spin)
    except ImportError:
        pass
    atoms.info.update({"charge": charge, "spin": spin})
    pinned_positions = atoms.get_positions().copy()
    base = uma_calculator(model, task)
    calc = counting_calculator(base)
    atoms.calc = calc
    # The optimiser opens its log immediately, so the destination has to
    # exist before it is constructed, not before the geometry is written.
    con_out.parent.mkdir(parents=True, exist_ok=True)
    log = str(con_out.parent / (con_out.stem + "_relax.log"))
    t0 = time.time()
    if minimizer == "rgmin":
        iters, optimiser = relax_rgmin(atoms, fmax, steps)
        fmax_final = float(abs(atoms.get_forces()).max())
    else:
        opt = LBFGS(atoms, logfile=log)
        opt.run(fmax=fmax, steps=steps)
        iters = int(opt.get_number_of_steps())
        fmax_final = float(abs(atoms.get_forces()).max())
        optimiser = "LBFGS"
        # ASE fallback keeps the old ladder. rgmin is one L-BFGS call.
        if fmax_final > fmax:
            from ase.optimize import FIRE

            fire = FIRE(atoms, logfile=log)
            fire.run(fmax=fmax, steps=steps * 2)
            iters += int(fire.get_number_of_steps())
            fmax_final = float(abs(atoms.get_forces()).max())
            optimiser = "LBFGS+FIRE"
            if fmax_final > fmax:
                opt2 = LBFGS(atoms, logfile=log)
                opt2.run(fmax=fmax, steps=steps)
                iters += int(opt2.get_number_of_steps())
                fmax_final = float(abs(atoms.get_forces()).max())
                optimiser = "LBFGS+FIRE+LBFGS"
    rmsd = kabsch_rmsd(pinned_positions, atoms.get_positions())
    io.write_atoms(con_out, atoms)
    return {
        "input": str(con_in),
        "input_sha256": sha256_of(con_in),
        "output": str(con_out),
        "output_sha256": sha256_of(con_out),
        "iterations": iters,
        "optimiser": optimiser,
        "calls": int(calc.n_calls),
        "rmsd_from_pinned_A": rmsd,
        "fmax_final_eV_A": fmax_final,
        "converged": bool(fmax_final <= fmax),
        "energy_eV": float(atoms.get_potential_energy()),
        "wall_s": round(time.time() - t0, 3),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baker-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", default="uma-s-1p1")
    ap.add_argument("--task", default="omol")
    ap.add_argument("--fmax", type=float, default=0.0514221)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--only", default=None)
    ap.add_argument(
        "--minimizer",
        choices=("rgmin", "ase"),
        default="rgmin",
        help="rgmin: one rgmin L-BFGS call (default). ase: LBFGS then FIRE fallback only.",
    )
    # Above this the relaxed endpoint is a different structure, not a
    # refinement of the pinned one, and the cell is then benchmarking a
    # different reaction than the Baker set defines. That is a chemistry
    # decision, so it is flagged rather than resolved here.
    ap.add_argument("--basin-rmsd", type=float, default=0.3)
    args = ap.parse_args(argv)

    labels = sorted(p.name for p in args.baker_dir.iterdir() if p.is_dir())
    if args.only:
        labels = [x for x in labels if x == args.only]
    if not labels:
        print("no labels found", file=sys.stderr)
        return 2

    entries = {}
    failures = []
    basin_moved = []
    for label in labels:
        charge, spin = BAKER_CHARGE_SPIN.get(label, DEFAULT_CHARGE_SPIN)
        rec = {"charge": charge, "spin": spin, "endpoints": {}}
        for which in ("reactant", "product"):
            src = args.baker_dir / label / f"{which}.con"
            dst = args.out_dir / label / f"{which}.con"
            if not src.is_file():
                failures.append(f"{label}/{which}: missing input")
                continue
            print(f"=== {label} {which} charge={charge} spin={spin}", flush=True)
            try:
                rec["endpoints"][which] = relax_one(
                    src,
                    dst,
                    args.model,
                    args.task,
                    charge,
                    spin,
                    args.fmax,
                    args.steps,
                    args.minimizer,
                )
            except Exception as exc:  # a failed pair must not be silent
                failures.append(f"{label}/{which}: {type(exc).__name__}: {exc}")
                print(f"FAIL {label} {which}: {exc}", file=sys.stderr, flush=True)
                continue
            got = rec["endpoints"][which]
            got["basin_changed"] = bool(got["rmsd_from_pinned_A"] > args.basin_rmsd)
            if got["basin_changed"]:
                basin_moved.append(
                    f"{label}/{which}: rmsd {got['rmsd_from_pinned_A']:.3f} A"
                )
            if not got["converged"]:
                failures.append(
                    f"{label}/{which}: fmax {got['fmax_final_eV_A']:.4g} > {args.fmax}"
                )
            print(
                f"    fmax={got['fmax_final_eV_A']:.5f} "
                f"iters={got['iterations']} calls={got['calls']} "
                f"rmsd={got['rmsd_from_pinned_A']:.3f} "
                f"opt={got['optimiser']}"
                f"{'  BASIN-CHANGED' if got['basin_changed'] else ''}",
                flush=True,
            )
        entries[label] = rec

    manifest = {
        "derived_from": str(args.baker_dir),
        "relaxer": (
            "rgmin.LBFGS" if args.minimizer == "rgmin" else "ase.optimize.LBFGS"
        ),
        "minimizer": args.minimizer,
        "criterion": "max component of the Cartesian force",
        "fmax_eV_A": args.fmax,
        "max_steps": args.steps,
        "model": args.model,
        "task": args.task,
        "charge_spin_table": BAKER_CHARGE_SPIN,
        "basin_rmsd_threshold_A": args.basin_rmsd,
        "labels": entries,
        "failures": failures,
        "basin_changed": basin_moved,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(f"\n{len(entries)} labels, {len(failures)} failures")
    for f in failures:
        print("  ", f)
    if basin_moved:
        print(
            f"\n{len(basin_moved)} endpoints left the pinned basin; those "
            f"cells benchmark a different reaction than the Baker set "
            f"defines and need a decision:"
        )
        for b in basin_moved:
            print("  ", b)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
