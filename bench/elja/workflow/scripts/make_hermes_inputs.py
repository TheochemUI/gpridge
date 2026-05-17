#!/usr/bin/env python3
"""Prepare gprd inputs for one Hermes ZBL dimer system.

Per-system outputs (under `<out_dir>/`):
    pos.con            -- centered .con (cell [25,25,25])
    direction.dat      -- initial dimer orientation (deterministic Gaussian
                          on a per-system seed; matches Hermes' magnitude)
    params.bin         -- gpr_optim CapnProto config (copy of the d016 baseline)

Reads the .xyz frame for `<spin>/<id>.xyz` out of the Hermes
`data/sella_si_data.zip` shipped with `../gprd_zbl/`. Centers the
cell to [25,25,25] (matches eOn gh-188 workaround used by Hermes).

The deterministic direction.dat is a unit-norm Gaussian seeded from
the system label, so reps are reproducible across runs without
having to ship the original eOn MinModeExplorer outputs. This
deviates from the original Hermes recipe (which used the softest
eigenmode) but is acceptable for the bench because we measure
*time-to-saddle* and *endpoint accuracy*, both of which are
displacement-invariant once the dimer converges.

Usage:
    python make_dimer_inputs.py \
        --spin singlet --id 016 \
        --hermes-zip ../../gprd_zbl/data/sella_si_data.zip \
        --params-template ../../../TheochemUI/gpr_optim/bench_data/petmad/d016_params.bin \
        --out-dir results/dimer/_inputs/singlet/016
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def _seed_from_label(spin: str, idx: str) -> int:
    """Deterministic 32-bit seed from the (spin, id) tuple."""
    h = hashlib.sha256(f"{spin}/{idx}".encode()).digest()
    return int.from_bytes(h[:4], "big")


def _ase_or_die():
    try:
        import ase.io  # noqa: F401
        return ase
    except ImportError:
        sys.exit(
            "ase not on path; install via 'pixi install -e run' "
            "(part of the metatomic stack)"
        )


def write_pos_con(zip_path: Path, spin: str, idx: str, out_path: Path) -> int:
    """Extract the .xyz, write a centered .con, return atom count."""
    import ase
    import ase.io

    # Hermes ZIP uses pluralised dirs: sella_si/singlets/, sella_si/doublets/
    with ZipFile(zip_path, "r") as z:
        member = f"sella_si/{spin}s/{idx}.xyz"
        with z.open(member, "r") as fh:
            atoms = ase.io.read(StringIO(fh.read().decode()), format="xyz")
    atoms.set_cell([25.0, 25.0, 25.0])
    atoms.center()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ase.io.write(str(out_path), atoms)
    return len(atoms)


def write_direction(out_path: Path, n_atoms: int, seed: int,
                    magnitude: float = 0.01) -> None:
    """Deterministic unit-norm Gaussian, scaled to magnitude."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n_atoms, 3))
    v /= np.linalg.norm(v)
    v *= magnitude
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        for row in v:
            fh.write(f"{row[0]:.10e} {row[1]:.10e} {row[2]:.10e}\n")


def copy_params_bin(template: Path, out_path: Path) -> None:
    if not template.exists():
        sys.exit(
            f"params template not found: {template}; regenerate via "
            "TheochemUI/gpr_optim/scripts/prepare_petmad_assets.py first"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(template, out_path)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--spin", required=True, choices=["singlet", "doublet"])
    ap.add_argument("--id", required=True, help="zero-padded 3-digit Hermes id")
    ap.add_argument("--hermes-zip", type=Path, required=True)
    ap.add_argument("--params-template", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--magnitude", type=float, default=0.01,
                    help="initial dimer displacement magnitude (Angstrom)")
    args = ap.parse_args()

    seed = _seed_from_label(args.spin, args.id)
    n_atoms = write_pos_con(
        args.hermes_zip, args.spin, args.id, args.out_dir / "pos.con",
    )
    write_direction(
        args.out_dir / "direction.dat", n_atoms, seed, args.magnitude,
    )
    copy_params_bin(args.params_template, args.out_dir / "params.bin")
    print(
        f"prepared {args.spin}/{args.id}: {n_atoms} atoms, seed={seed}, "
        f"out={args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
