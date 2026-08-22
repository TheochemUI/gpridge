#!/usr/bin/env python3
"""Verify a relaxed endpoint against the reaction the saddle actually connects.

Relaxing a pinned endpoint can land in a different minimum, and an RMSD
threshold cannot say whether that matters: 0.3 A is a number someone
picked. The reaction itself can say. Displacing off the reference saddle
along its imaginary mode and relaxing each way gives the two minima that
saddle connects, on this potential. If a relaxed endpoint matches one of
them it is in the right basin whatever its RMSD to the pinned geometry;
if it matches neither, that cell is no longer the Baker reaction.

The verdict is per endpoint and is reported, not applied: replacing a
geometry in a benchmark is a decision for a person.

Usage::

  python irc_verify_endpoints.py \\
      --saddle-dir bench_data/baker/reference_saddles \\
      --relaxed-dir bench_data/baker/endpoints-uma \\
      --out irc_verdicts.json --labels 15_hocl 10_tetrazine 16_h2po4_anion
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from relax_baker_endpoints_uma import (  # noqa: E402
    BAKER_CHARGE_SPIN,
    DEFAULT_CHARGE_SPIN,
    counting_calculator,
    kabsch_rmsd,
    uma_calculator,
)


def finite_difference_hessian(atoms, delta: float = 0.01) -> np.ndarray:
    """Central-difference Cartesian Hessian, symmetrised.

    Small molecules only; the cost is 6N gradient calls. The symmetry
    average is not cosmetic, an unsymmetric numerical Hessian gives
    complex pairs and there is then no single imaginary mode to follow.
    """
    n = len(atoms) * 3
    pos0 = atoms.get_positions().copy()
    h = np.zeros((n, n))
    for i in range(n):
        a, c = divmod(i, 3)
        for sign in (1, -1):
            pos = pos0.copy()
            pos[a, c] += sign * delta
            atoms.set_positions(pos)
            g = -atoms.get_forces().reshape(-1)
            h[i] += sign * g / (2.0 * delta)
    atoms.set_positions(pos0)
    return 0.5 * (h + h.T)


def imaginary_mode(atoms, delta: float) -> tuple[np.ndarray, float]:
    """Lowest-eigenvalue Cartesian mode and its eigenvalue."""
    h = finite_difference_hessian(atoms, delta)
    vals, vecs = np.linalg.eigh(h)
    return vecs[:, 0].reshape(-1, 3), float(vals[0])


def relax_from(atoms, calc, fmax: float, steps: int):
    from ase.optimize import LBFGS

    atoms.calc = calc
    opt = LBFGS(atoms, logfile=None)
    opt.run(fmax=fmax, steps=steps)
    return atoms, float(abs(atoms.get_forces()).max()), int(opt.get_number_of_steps())


def verify_one(label: str, saddle: Path, relaxed_dir: Path, model: str,
               task: str, fmax: float, steps: int, push: float,
               delta: float) -> dict:
    from ase.io import read

    charge, spin = BAKER_CHARGE_SPIN.get(label, DEFAULT_CHARGE_SPIN)
    ts = read(str(saddle))
    ts.info.update({"charge": charge, "spin": spin})
    base = uma_calculator(model, task)
    calc = counting_calculator(base)
    ts.calc = calc

    mode, eig = imaginary_mode(ts, delta)
    # A saddle has one negative eigenvalue. Without it there is no
    # reaction coordinate to follow and the cell cannot be verified this
    # way, which is a result rather than an error.
    if eig >= 0.0:
        return {
            "label": label, "charge": charge, "spin": spin,
            "lowest_eigenvalue": eig,
            "verdict": "reference geometry is not a saddle on this potential",
            "calls": int(calc.n_calls),
        }

    pos0 = ts.get_positions().copy()
    ends = {}
    for name, sign in (("forward", 1.0), ("reverse", -1.0)):
        walker = ts.copy()
        walker.info.update({"charge": charge, "spin": spin})
        walker.set_positions(pos0 + sign * push * mode)
        walker, got_fmax, iters = relax_from(walker, calc, fmax, steps)
        ends[name] = {
            "positions": walker.get_positions(),
            "fmax": got_fmax,
            "iterations": iters,
            "energy_eV": float(walker.get_potential_energy()),
        }

    out = {
        "label": label, "charge": charge, "spin": spin,
        "lowest_eigenvalue": eig,
        "push_A": push,
        "calls": int(calc.n_calls),
        "endpoints": {},
    }
    for which in ("reactant", "product"):
        rel = relaxed_dir / label / f"{which}.con"
        if not rel.is_file():
            out["endpoints"][which] = {"error": "relaxed geometry missing"}
            continue
        got = read(str(rel)).get_positions()
        d = {k: kabsch_rmsd(ends[k]["positions"], got) for k in ends}
        nearest = min(d, key=d.get)
        out["endpoints"][which] = {
            "rmsd_to_forward_A": d["forward"],
            "rmsd_to_reverse_A": d["reverse"],
            "nearest_irc_end": nearest,
            "rmsd_A": d[nearest],
        }
    for k, v in ends.items():
        out.setdefault("irc_ends", {})[k] = {
            "fmax": v["fmax"], "iterations": v["iterations"],
            "energy_eV": v["energy_eV"],
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--saddle-dir", type=Path, required=True)
    ap.add_argument("--relaxed-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--model", default="uma-s-1p1")
    ap.add_argument("--task", default="omol")
    ap.add_argument("--fmax", type=float, default=0.0514221)
    ap.add_argument("--steps", type=int, default=2000)
    # Far enough off the ridge to commit to one side, short enough not to
    # skip past the adjacent minimum.
    ap.add_argument("--push", type=float, default=0.15)
    ap.add_argument("--fd-delta", type=float, default=0.01)
    args = ap.parse_args(argv)

    results = []
    for label in args.labels:
        saddle = None
        for ext in (".xyz", ".con"):
            cand = args.saddle_dir / f"{label}{ext}"
            if cand.is_file():
                saddle = cand
                break
        if saddle is None:
            results.append({"label": label, "error": "no reference saddle"})
            continue
        print(f"=== {label} from {saddle.name}", flush=True)
        try:
            rec = verify_one(label, saddle, args.relaxed_dir, args.model,
                             args.task, args.fmax, args.steps, args.push,
                             args.fd_delta)
        except Exception as exc:
            results.append({"label": label,
                            "error": f"{type(exc).__name__}: {exc}"})
            print(f"FAIL {label}: {exc}", file=sys.stderr, flush=True)
            continue
        results.append(rec)
        for which, e in rec.get("endpoints", {}).items():
            if "rmsd_A" in e:
                print(f"    {which:9s} nearest={e['nearest_irc_end']:8s} "
                      f"rmsd={e['rmsd_A']:.3f} A "
                      f"(fwd {e['rmsd_to_forward_A']:.3f} / "
                      f"rev {e['rmsd_to_reverse_A']:.3f})", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, default=float) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
