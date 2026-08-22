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

# Charge and spin per Baker label, matching the parity-validated table in
# bench/elja/workflow/materialize_systems.py. A wrong multiplicity is not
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


def counting_calculator(base):
    """Wrap a calculator so the relaxation reports real PES calls."""
    from ase.calculators.calculator import Calculator, all_changes

    class Counting(Calculator):
        implemented_properties = list(base.implemented_properties)

        def __init__(self):
            super().__init__()
            self.n_calls = 0

        def calculate(self, atoms=None, properties=("energy",),
                      system_changes=all_changes):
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


def relax_one(con_in: Path, con_out: Path, model: str, task: str,
              charge: int, spin: int, fmax: float, steps: int) -> dict:
    from ase.io import read, write
    from ase.optimize import LBFGS

    atoms = read(str(con_in))
    # A wrong multiplicity is a different surface, so the parity check
    # runs before any force is evaluated.
    try:
        from rgpycrumbs.uma import validate_spin

        validate_spin(atoms.get_atomic_numbers(), charge=charge, spin=spin)
    except ImportError:
        pass
    atoms.info.update({"charge": charge, "spin": spin})
    base = uma_calculator(model, task)
    calc = counting_calculator(base)
    atoms.calc = calc
    # The optimiser opens its log immediately, so the destination has to
    # exist before it is constructed, not before the geometry is written.
    con_out.parent.mkdir(parents=True, exist_ok=True)
    opt = LBFGS(atoms, logfile=str(con_out.parent / (con_out.stem + "_relax.log")))
    t0 = time.time()
    opt.run(fmax=fmax, steps=steps)
    forces = atoms.get_forces()
    # Max-component, the campaign criterion, not the per-atom norm.
    fmax_final = float(abs(forces).max())
    write(str(con_out), atoms)
    return {
        "input": str(con_in),
        "input_sha256": sha256_of(con_in),
        "output": str(con_out),
        "output_sha256": sha256_of(con_out),
        "iterations": int(opt.get_number_of_steps()),
        "calls": int(calc.n_calls),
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
    args = ap.parse_args(argv)

    labels = sorted(p.name for p in args.baker_dir.iterdir() if p.is_dir())
    if args.only:
        labels = [x for x in labels if x == args.only]
    if not labels:
        print("no labels found", file=sys.stderr)
        return 2

    entries = {}
    failures = []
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
                    src, dst, args.model, args.task, charge, spin,
                    args.fmax, args.steps
                )
            except Exception as exc:  # a failed pair must not be silent
                failures.append(f"{label}/{which}: {type(exc).__name__}: {exc}")
                print(f"FAIL {label} {which}: {exc}", file=sys.stderr, flush=True)
                continue
            got = rec["endpoints"][which]
            if not got["converged"]:
                failures.append(
                    f"{label}/{which}: fmax {got['fmax_final_eV_A']:.4g} > {args.fmax}"
                )
            print(f"    fmax={got['fmax_final_eV_A']:.5f} "
                  f"iters={got['iterations']} calls={got['calls']}", flush=True)
        entries[label] = rec

    manifest = {
        "derived_from": str(args.baker_dir),
        "relaxer": "ase.optimize.LBFGS",
        "criterion": "max component of the Cartesian force",
        "fmax_eV_A": args.fmax,
        "max_steps": args.steps,
        "model": args.model,
        "task": args.task,
        "charge_spin_table": BAKER_CHARGE_SPIN,
        "labels": entries,
        "failures": failures,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    print(f"\n{len(entries)} labels, {len(failures)} failures")
    for f in failures:
        print("  ", f)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
