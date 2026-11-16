#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "ase",
#   "numpy",
#   "pycapnp",
#   "readcon>=0.23.2",
# ]
# ///
"""Prepare gprd inputs for one Hermes dimer system.

Per-system outputs (under `<out_dir>/`):
    pos.con            -- centered .con (cell [25,25,25])
    direction.dat      -- initial dimer orientation
    params.bin         -- gpr_optim CapnProto config generated from TOML

Reads `sella_si/{spin}s/{id}.xyz` from the JCTC 2025 SI archive
(`data/sella_si_data.zip`, doi:10.1021/acs.jctc.5c00866). That zip is
the 500-xyz molecular-reactions set named by
`bench/elja/baselines/sella_gprd_jctc.csv`. ChemPhysChem
10.1002/cphc.202500730 is the FPS-EMD prune paper, not this archive.

Default path (no `--displacement-root`): center the xyz in a
[25,25,25] cell and write a seeded unit-norm direction. An optional
`--displacement-root` may copy a precomputed pos.con / direction.dat /
displacement.con triple; if that flag is set and the triple is
missing, the script exits. gprd is not invoked here and never takes
`--potential eon`.

Usage:
    uv run --script make_hermes_inputs.py \
        --spin singlet --id 016 \
        --hermes-zip ../../gprd_zbl/data/sella_si_data.zip \
        --params-toml ../../../TheochemUI/gpr_optim/bench_data/petmad/d016_params.toml \
        --schema ../../../TheochemUI/gpr_optim/schema/gprd_params.capnp \
        --out-dir results/dimer/_inputs/singlet/016
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _seed_from_label(spin: str, idx: str) -> int:
    """Deterministic 32-bit seed from the (spin, id) tuple."""
    h = hashlib.sha256(f"{spin}/{idx}".encode()).digest()
    return int.from_bytes(h[:4], "big")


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


def write_pos_con(zip_path: Path, spin: str, idx: str, out_path: Path) -> int:
    """Extract the .xyz, write a centered .con, return atom count."""
    io = _con_io()
    # Hermes ZIP uses pluralised dirs: sella_si/singlets/, sella_si/doublets/
    with ZipFile(zip_path, "r") as z:
        member = f"sella_si/{spin}s/{idx}.xyz"
        text = z.read(member).decode()
    staged = out_path.with_suffix(".xyz")
    staged.parent.mkdir(parents=True, exist_ok=True)
    staged.write_text(text, encoding="utf-8")
    try:
        atoms = io.read_structure(staged)
    finally:
        staged.unlink(missing_ok=True)
    atoms.set_cell([25.0, 25.0, 25.0])
    atoms.center()
    io.write_atoms(out_path, atoms)
    return len(atoms)


def _spin_dir(spin: str) -> str:
    return f"{spin}s"


def copy_displacement_inputs(
    root: Path | None, spin: str, idx: str, out_dir: Path
) -> bool:
    if root is None:
        return False
    source = root / _spin_dir(spin) / idx
    required = ("pos.con", "direction.dat", "displacement.con")
    if not all((source / name).exists() for name in required):
        return False
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in required:
        shutil.copy2(source / name, out_dir / name)
    return True


def count_direction_atoms(path: Path) -> int:
    with path.open() as fh:
        return sum(1 for line in fh if line.strip())


def write_direction(
    out_path: Path, n_atoms: int, seed: int, magnitude: float = 0.01
) -> None:
    """Deterministic unit-norm Gaussian, scaled to magnitude."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n_atoms, 3))
    v /= np.linalg.norm(v)
    v *= magnitude
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        for row in v:
            fh.write(f"{row[0]:.10e} {row[1]:.10e} {row[2]:.10e}\n")


def write_params_bin(
    params_toml: Path | None, schema: Path | None, template: Path | None, out_path: Path
) -> None:
    if params_toml is not None:
        if schema is None:
            sys.exit("--schema is required with --params-toml")
        if not params_toml.exists():
            sys.exit(f"params TOML not found: {params_toml}")
        if not schema.exists():
            sys.exit(f"Cap'n Proto schema not found: {schema}")
        repo = _repo_root()
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from scripts.prepare_petmad_assets import write_capnp_params

        write_capnp_params(params_toml, schema, out_path)
        return

    if template is None:
        sys.exit("one of --params-toml or --params-template is required")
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
    ap.add_argument("--params-toml", type=Path)
    ap.add_argument("--schema", type=Path)
    ap.add_argument("--params-template", type=Path)
    ap.add_argument("--displacement-root", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--magnitude",
        type=float,
        default=0.01,
        help="initial dimer displacement magnitude (Angstrom)",
    )
    args = ap.parse_args()

    seed = _seed_from_label(args.spin, args.id)
    used_displacement = copy_displacement_inputs(
        args.displacement_root,
        args.spin,
        args.id,
        args.out_dir,
    )
    if used_displacement:
        n_atoms = count_direction_atoms(args.out_dir / "direction.dat")
    else:
        if args.displacement_root is not None:
            source = args.displacement_root / _spin_dir(args.spin) / args.id
            sys.exit(
                "missing eOn displacement fixture with pos.con, "
                f"direction.dat, displacement.con: {source}"
            )
        n_atoms = write_pos_con(
            args.hermes_zip,
            args.spin,
            args.id,
            args.out_dir / "pos.con",
        )
        write_direction(
            args.out_dir / "direction.dat",
            n_atoms,
            seed,
            args.magnitude,
        )
    write_params_bin(
        args.params_toml,
        args.schema,
        args.params_template,
        args.out_dir / "params.bin",
    )
    print(
        f"prepared {args.spin}/{args.id}: {n_atoms} atoms, "
        f"displacement={'eon' if used_displacement else f'seed={seed}'}, "
        f"out={args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
