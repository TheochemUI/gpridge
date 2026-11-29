#!/usr/bin/env python3
"""Build an endpoint set from the two ends of each reaction path.

Relaxing a pinned endpoint asks it to fall to a minimum and hopes the
minimum is the right one. It often is not: on this potential the
protocol fixed three negative barriers, introduced a new one, and broke
two cells outright. Endpoints taken from the path through the reference
saddle do not have that failure mode. Both ends descend from the same
saddle, so each brackets it, and the barrier to that saddle is positive
by construction rather than by inspection.

Which end is the reactant is decided by matching against the existing
endpoint set, so the direction of every reaction is preserved and a
barrier reported as forward stays forward.

The positive-barrier property is checked, not assumed: a cell whose
energies do not bracket the saddle is reported and left out.

Usage::

  python assemble_irc_endpoints.py \\
      --irc-geoms  <dir written by irc_verify_endpoints --write-geoms> \\
      --reference  bench_data/baker/endpoints \\
      --saddle-dir bench_data/baker/reference_saddles \\
      --out-dir    bench_data/baker/endpoints-irc
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from relax_baker_endpoints_uma import (  # noqa: E402
    BAKER_CHARGE_SPIN,
    DEFAULT_CHARGE_SPIN,
    counting_calculator,
    kabsch_rmsd,
    uma_calculator,
)


def _con_io():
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
    import importlib

    return importlib.import_module("con_io")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def energy_of(atoms, calc) -> float:
    atoms.calc = calc
    return float(atoms.get_potential_energy())


def assemble_one(
    label: str,
    irc_dir: Path,
    ref_dir: Path,
    saddle_dir: Path,
    out_dir: Path,
    model: str,
    task: str,
) -> dict:
    io = _con_io()
    fwd = irc_dir / label / "irc_forward.con"
    rev = irc_dir / label / "irc_reverse.con"
    if not (fwd.is_file() and rev.is_file()):
        return {"label": label, "error": "IRC ends missing"}

    charge, spin = BAKER_CHARGE_SPIN.get(label, DEFAULT_CHARGE_SPIN)
    ends = {
        "forward": io.read_structure(fwd),
        "reverse": io.read_structure(rev),
    }

    # Direction is inherited, not invented: whichever end sits closer to
    # the reference reactant is the reactant, so a forward barrier stays
    # the forward barrier of the same reaction.
    reference = {
        path.name: io.atoms_from_frame(frame)
        for path, frame in io.select_endpoint_frames(ref_dir / label)
    }
    if "reactant.con" not in reference:
        return {"label": label, "error": "reference reactant missing"}
    ref_r = reference["reactant.con"]
    d = {
        k: kabsch_rmsd(v.get_positions(), ref_r.get_positions())
        for k, v in ends.items()
    }
    react_key = min(d, key=d.get)
    prod_key = "reverse" if react_key == "forward" else "forward"

    saddle = None
    for ext in (".xyz", ".con"):
        cand = saddle_dir / f"{label}{ext}"
        if cand.is_file():
            saddle = io.read_structure(cand)
            break
    if saddle is None:
        return {"label": label, "error": "no reference saddle"}

    base = uma_calculator(model, task)
    calc = counting_calculator(base)
    for a in (ends["forward"], ends["reverse"], saddle):
        a.info.update({"charge": charge, "spin": spin})
    e_r = energy_of(ends[react_key], calc)
    e_p = energy_of(ends[prod_key], calc)
    e_s = energy_of(saddle, calc)
    fwd_barrier = e_s - e_r
    rev_barrier = e_s - e_p
    # The construction is supposed to make both positive. Checking is
    # cheap and a cell that fails it is telling us the path did not end
    # where it should.
    brackets = fwd_barrier > 0.0 and rev_barrier > 0.0

    rec = {
        "label": label,
        "charge": charge,
        "spin": spin,
        "reactant_from": react_key,
        "product_from": prod_key,
        "rmsd_to_reference_reactant_A": d[react_key],
        "forward_barrier_eV": fwd_barrier,
        "reverse_barrier_eV": rev_barrier,
        "brackets_saddle": brackets,
        "calls": int(calc.n_calls),
    }
    if not brackets:
        return rec

    dest = out_dir / label
    dest.mkdir(parents=True, exist_ok=True)
    io.write_atoms(dest / "reactant.con", ends[react_key])
    io.write_atoms(dest / "product.con", ends[prod_key])
    rec["reactant_sha256"] = sha256_of(dest / "reactant.con")
    rec["product_sha256"] = sha256_of(dest / "product.con")
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--irc-geoms", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--saddle-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", default="uma-s-1p1")
    ap.add_argument("--task", default="omol")
    args = ap.parse_args(argv)

    labels = sorted(p.name for p in args.irc_geoms.iterdir() if p.is_dir())
    if not labels:
        print("no IRC geometries found", file=sys.stderr)
        return 2

    records, rejected = [], []
    for label in labels:
        print(f"=== {label}", flush=True)
        rec = assemble_one(
            label,
            args.irc_geoms,
            args.reference,
            args.saddle_dir,
            args.out_dir,
            args.model,
            args.task,
        )
        records.append(rec)
        if rec.get("error") or not rec.get("brackets_saddle"):
            rejected.append(label)
            print(
                f"    REJECTED: {rec.get('error') or 'does not bracket its saddle'}",
                flush=True,
            )
        else:
            print(
                f"    reactant={rec['reactant_from']:8s} "
                f"fwd={rec['forward_barrier_eV']:+.4f} "
                f"rev={rec['reverse_barrier_eV']:+.4f}",
                flush=True,
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "derived_from": str(args.saddle_dir),
                "construction": "both endpoints are the two ends of the path "
                "through the reference saddle",
                "direction_rule": "the end nearer the reference reactant is "
                "the reactant",
                "model": args.model,
                "task": args.task,
                "labels": records,
                "rejected": rejected,
            },
            indent=2,
            sort_keys=True,
            default=float,
        )
        + "\n"
    )
    ok = len(records) - len(rejected)
    print(f"\n{ok} of {len(records)} cells bracket their saddle")
    if rejected:
        print("rejected:", " ".join(rejected))
    return 1 if rejected else 0


if __name__ == "__main__":
    raise SystemExit(main())
