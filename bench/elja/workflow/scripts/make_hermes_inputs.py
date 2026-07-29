#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "ase",
#   "numpy",
#   "pycapnp",
# ]
# ///
"""Prepare gprd inputs for one Hermes ZBL dimer system.

Per-system outputs (under `<out_dir>/`):
    pos.con            -- centered .con (cell [25,25,25])
    direction.dat      -- initial dimer orientation
    params.bin         -- gpr_optim CapnProto config generated from TOML

Reads the .xyz frame for `<spin>/<id>.xyz` out of the Hermes
`data/sella_si_data.zip` shipped with `../gprd_zbl/`. Centers the
cell to [25,25,25] unless an eOn displacement directory supplies the
original pos.con, direction.dat, and displacement.con. The original
softest-mode displacement is the benchmark fixture when available.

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
from io import StringIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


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


def published_prior_dof(pos_con: Path) -> int:
    """Student-t degrees of freedom the published driver derives per system.

    ``max(28, 2 * (pairs + 1))`` over the unordered element pairs of the
    moving atoms, so a system with more element types carries a broader
    lengthscale prior. A fixed value understates it for every system.
    """
    ase = _ase_or_die()
    from ase.constraints import FixAtoms

    atoms = ase.io.read(str(pos_con), format="eon")
    fixed: set[int] = set()
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            fixed.update(int(i) for i in constraint.get_indices())
    moving = {
        n for i, n in enumerate(atoms.get_atomic_numbers()) if i not in fixed
    }
    if not moving:
        return 28
    types = len(moving)
    pairs = types * (types + 1) // 2
    return max(28, 2 * (pairs + 1))


def write_params_bin(
    params_toml: Path | None,
    schema: Path | None,
    template: Path | None,
    out_path: Path,
    prior_dof: int | None = None,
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
        from scripts.prepare_petmad_assets import (
            populate_message_from_toml,
            write_capnp_params,
        )

        if prior_dof is None:
            write_capnp_params(params_toml, schema, out_path)
            return

        import tomllib

        import capnp

        with params_toml.open("rb") as fh:
            config = tomllib.load(fh)
        config.setdefault("gpr", {}).setdefault("prior", {})["nu"] = float(
            prior_dof
        )
        message = populate_message_from_toml(config, capnp.load(str(schema)))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("wb") as fh:
            message.write(fh)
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
    prior_dof = published_prior_dof(args.out_dir / "pos.con")
    write_params_bin(
        args.params_toml,
        args.schema,
        args.params_template,
        args.out_dir / "params.bin",
        prior_dof,
    )
    print(
        f"prepared {args.spin}/{args.id}: {n_atoms} atoms, prior_dof={prior_dof}, "
        f"displacement={'eon' if used_displacement else f'seed={seed}'}, "
        f"out={args.out_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
