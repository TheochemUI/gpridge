#!/usr/bin/env python3
"""FSM-RIC + ASE dimer baseline for one Baker cell on UMA omol.

Reconstruction of the terra campaign driver whose only copy lived in
/tmp. Settings follow the recorded ``summary.json`` blocks of the
uma-baker24-fsm-ric campaign: mlfsm FreezingString with RIC
interpolation, Cartesian optimizer, L-BFGS-B, maxiter 2, maxls 3,
dmax 0.3 A, 18 minimum nodes, then an ASE dimer (order 1) transition
state refine to the campaign force tolerance. Every calculator
invocation is counted through a wrapping calculator so the reported
totals are PES calls, not optimizer iterations.

The cell directory must hold ``rxn/{initial.xyz,chg,mult}`` (mlfsm
convention). ``initial.xyz`` is a single MULTI-FRAME file: frame 0 is
the reactant and frame 1 the product, which is what ``load_xyz``
indexes. There is no ``final.xyz``; staging the two geometries as
separate single-frame files leaves mlfsm with one frame, a string of
zero length, and a node-growth loop that never terminates while
reporting ``DIST: 0.000``. Charge and multiplicity come from those files;
``--mult`` overrides the file and is validated against electron
parity via rgpycrumbs when available.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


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


def counting_calculator(base):
    """Wrap an ASE calculator; count each real calculate() call."""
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


def uma_calculator(model: str, task_name: str):
    import torch
    from fairchem.core import FAIRChemCalculator, pretrained_mlip

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = pretrained_mlip.get_predict_unit(model, device=dev)
    return FAIRChemCalculator(predictor, task_name=task_name)


def run_cell(
    cell_dir: Path,
    *,
    model: str = "uma-s-1p1",
    task_name: str = "omol",
    nnodes_min: int = 18,
    maxiter: int = 2,
    maxls: int = 3,
    dmax: float = 0.3,
    method: str = "L-BFGS-B",
    fmax: float = 0.0514221,
    mult_override: int | None = None,
    dimer_max_steps: int = 2000,
) -> dict:
    from mlfsm.cos import FreezingString
    from mlfsm.opt import CartesianOptimizer
    from mlfsm.utils import load_xyz

    rxn = cell_dir / "rxn"
    reactant, product = load_xyz(rxn)
    chg = int((rxn / "chg").read_text())
    mult = int((rxn / "mult").read_text())
    if mult_override is not None:
        # Explicit override skips parity validation: it is the knob for
        # deliberately reproducing a historical wrong-spin run.
        mult = int(mult_override)
    else:
        try:
            from rgpycrumbs.uma import validate_spin

            validate_spin(reactant.get_atomic_numbers(), charge=chg, spin=mult)
        except ImportError:
            pass

    for atoms in (reactant, product):
        atoms.info.update({"charge": chg, "spin": mult})
        chg_list = atoms.get_initial_charges()
        chg_list[0] = chg
        mm = atoms.get_initial_magnetic_moments()
        mm[0] = mult - 1
        atoms.set_initial_charges(chg_list)
        atoms.set_initial_magnetic_moments(mm)

    base = uma_calculator(model, task_name)
    fsm_calc = counting_calculator(base)

    t0 = time.monotonic()
    string = FreezingString(reactant, product, nnodes_min, "ric", 100, 0.0, output=None)
    optimizer = CartesianOptimizer(fsm_calc, method, maxiter, maxls, dmax)
    while string.growing:
        string.grow()
        string.optimize(optimizer)
    fsm_secs = time.monotonic() - t0

    # Final string is the reactant-side nodes plus the product side
    # reversed. Optimized nodes carry stored energies; only the frozen
    # endpoints are None and cost the two extra evaluations the
    # recorded campaigns show (fsm_wrapper_calls = ngrad + 2).
    nodes = list(string.r_string) + list(reversed(string.p_string))
    stored = list(string.r_energy) + list(reversed(string.p_energy))
    energies = []
    for img, e in zip(nodes, stored):
        if e is None:
            probe = img.copy()
            probe.info.update({"charge": chg, "spin": mult})
            probe.calc = fsm_calc
            e = float(probe.get_potential_energy())
        energies.append(float(e))
    peak = int(np.argmax(energies))
    guess = nodes[peak].copy()
    guess.info.update({"charge": chg, "spin": mult})

    from ase.mep.dimer import DimerControl, MinModeAtoms, MinModeTranslate

    ts_calc = counting_calculator(base)
    guess.calc = ts_calc
    control = DimerControl(
        initial_eigenmode_method="displacement",
        displacement_method="gauss",
        order=1,
        logfile=str(cell_dir / "dimer.log"),
    )
    mma = MinModeAtoms(guess, control)
    mma.displace()
    t1 = time.monotonic()
    opt = MinModeTranslate(mma, logfile=str(cell_dir / "dimer_opt.log"))
    opt.run(fmax=fmax, steps=dimer_max_steps)
    ts_secs = time.monotonic() - t1

    forces = mma.get_forces()
    ts_fmax = float(np.sqrt((forces**2).sum(axis=1)).max())
    ts_energy = float(mma.get_potential_energy())

    # Endpoint energies were already evaluated for peak selection.
    e_reactant = energies[0]
    e_product = energies[-1]

    _con_io().write_atoms(cell_dir / "ts.con", mma.atoms)

    from mlfsm import __version__ as mlfsm_version

    summary = {
        "label": cell_dir.name,
        "charge": chg,
        "spin": mult,
        "mlfsm_version": mlfsm_version,
        "fsm_string_ngrad": int(string.ngrad),
        "fsm_wrapper_calls": int(fsm_calc.n_calls),
        "ts_wrapper_calls": int(ts_calc.n_calls),
        "total_wrapper_calls": int(fsm_calc.n_calls + ts_calc.n_calls),
        "ts_converged": bool(ts_fmax <= fmax),
        "ts_fmax_eV_A": ts_fmax,
        "fmax_tol_eV_A": fmax,
        "fsm_guess_energy_eV": float(energies[peak]),
        "ts_energy_eV": ts_energy,
        "reactant_energy_eV": e_reactant,
        "product_energy_eV": e_product,
        "forward_barrier_eV": ts_energy - e_reactant,
        "reverse_barrier_eV": ts_energy - e_product,
        "n_nodes": len(nodes),
        "fsm_secs": fsm_secs,
        "ts_secs": ts_secs,
        "settings": {
            "interp": "ric",
            "optcoords": "cart",
            "N_nodes": nnodes_min,
            "N_opt": maxiter,
            "N_ls": maxls,
            "dmax_A": dmax,
            "method": method,
            "ts": "ase_dimer_order_1",
            "calculator": model,
            "task_name": task_name,
        },
    }
    (cell_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cell_dir", type=Path)
    p.add_argument("--model", default="uma-s-1p1")
    p.add_argument("--task", default="omol")
    p.add_argument("--fmax", type=float, default=0.0514221)
    p.add_argument("--mult", type=int, default=None, help="Override rxn/mult.")
    args = p.parse_args()
    summary = run_cell(
        args.cell_dir,
        model=args.model,
        task_name=args.task,
        fmax=args.fmax,
        mult_override=args.mult,
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["ts_converged"] else 1


if __name__ == "__main__":
    sys.exit(main())
