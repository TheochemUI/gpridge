#!/usr/bin/env python3
"""Drive dest rgsaddle IrcSession on Baker cells with rgpot/UMA omol.

The surface is the same uma-s-1p1 omol calculator used by the Baker
endpoint relaxer. The stepper is dest: librgsaddle IrcSession (GS2 or
Morokuma) through the C ABI.

Usage::

  python baker_irc_dest.py \\
      --saddle-dir bench_data/baker/reference_saddles \\
      --endpoints-dir bench_data/baker/endpoints-uma \\
      --lib /path/to/librgsaddle.so \\
      --labels 01_hcn --kind gs2 --max-steps 80
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
from ctypes import CFUNCTYPE, POINTER, c_double, c_int32, c_int64, c_uint32, c_uint64, c_void_p
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from relax_baker_endpoints_uma import (  # noqa: E402
    BAKER_CHARGE_SPIN,
    DEFAULT_CHARGE_SPIN,
    kabsch_rmsd,
    uma_calculator,
)

RGSADDLE_OK = 0
RGSADDLE_IRC_GS2 = 0
RGSADDLE_IRC_MOROKUMA = 1
RGSADDLE_IRC_FORWARD = 0
RGSADDLE_IRC_REVERSE = 1
FMAX = 0.0514221


class Version(ctypes.Structure):
    _fields_ = [("major", c_uint32), ("minor", c_uint32)]


class SurfaceRequest(ctypes.Structure):
    _fields_ = [
        ("version", Version),
        ("flags", c_uint64),
        ("n_images", c_int64),
        ("n_atoms", c_int64),
        ("positions", POINTER(c_double)),
        ("energies", POINTER(c_double)),
        ("gradients", POINTER(c_double)),
    ]


class IrcConfig(ctypes.Structure):
    _fields_ = [
        ("version", Version),
        ("flags", c_uint64),
        ("dx", c_double),
        ("force_tol", c_double),
        ("max_move", c_double),
        ("max_inner", c_int64),
        ("kind", c_int32),
        ("direction", c_int32),
    ]


class Report(ctypes.Structure):
    _fields_ = [
        ("version", Version),
        ("flags", c_uint64),
        ("status", c_int32),
        ("reserved", c_int32),
        ("max_force", c_double),
        ("ci_index", c_int64),
        ("iteration", c_int64),
        ("curvature", c_double),
        ("rotations", c_int64),
    ]


SurfaceFn = CFUNCTYPE(c_int32, c_void_p, POINTER(SurfaceRequest))


def load_lib(path: Path):
    lib = ctypes.CDLL(str(path))
    lib.rgsaddle_irc_create_from_surface.restype = c_void_p
    lib.rgsaddle_irc_create_from_surface.argtypes = [
        POINTER(IrcConfig),
        c_int64,
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
        SurfaceFn,
        c_void_p,
    ]
    lib.rgsaddle_irc_step.restype = c_int32
    lib.rgsaddle_irc_step.argtypes = [c_void_p, SurfaceFn, c_void_p, POINTER(Report)]
    lib.rgsaddle_irc_position.restype = c_int32
    lib.rgsaddle_irc_position.argtypes = [c_void_p, POINTER(c_double)]
    lib.rgsaddle_irc_set_direction.restype = c_int32
    lib.rgsaddle_irc_set_direction.argtypes = [c_void_p, c_int32]
    lib.rgsaddle_irc_free.argtypes = [c_void_p]
    return lib


def read_xyz(path: Path) -> tuple[list[str], np.ndarray]:
    lines = path.read_text().splitlines()
    n = int(lines[0])
    syms = []
    pos = np.zeros((n, 3), dtype=float)
    for i, line in enumerate(lines[2 : 2 + n]):
        parts = line.split()
        syms.append(parts[0])
        pos[i] = [float(parts[1]), float(parts[2]), float(parts[3])]
    return syms, pos


def read_con_positions(path: Path) -> np.ndarray:
    from ase.io import read

    return read(str(path)).get_positions()


def make_surface(atoms):
    def _cb(_user, req_p):
        req = req_p.contents
        n = int(req.n_atoms)
        pos = np.ctypeslib.as_array(req.positions, shape=(n * 3,)).reshape(n, 3)
        atoms.set_positions(pos)
        e = float(atoms.get_potential_energy())
        g = -atoms.get_forces().reshape(-1)
        req.energies[0] = e
        for i, v in enumerate(g):
            req.gradients[i] = float(v)
        return RGSADDLE_OK

    return SurfaceFn(_cb)


def roll(lib, cfg, atoms, saddle, masses, mode, direction: int, max_steps: int):
    n = len(atoms)
    x = np.ascontiguousarray(saddle.reshape(-1), dtype=np.float64)
    m = np.ascontiguousarray(masses, dtype=np.float64)
    md = np.ascontiguousarray(mode.reshape(-1), dtype=np.float64)
    cfg.direction = direction
    surf = make_surface(atoms)
    sess = lib.rgsaddle_irc_create_from_surface(
        ctypes.byref(cfg),
        n,
        x.ctypes.data_as(POINTER(c_double)),
        m.ctypes.data_as(POINTER(c_double)),
        md.ctypes.data_as(POINTER(c_double)),
        surf,
        None,
    )
    if not sess:
        raise RuntimeError("rgsaddle_irc_create_from_surface returned NULL")
    report = Report()
    try:
        for _ in range(max_steps):
            rc = lib.rgsaddle_irc_step(sess, surf, None, ctypes.byref(report))
            if rc != RGSADDLE_OK:
                raise RuntimeError(f"irc_step rc={rc}")
            if report.status == 1:
                break
        out = np.zeros(n * 3, dtype=np.float64)
        lib.rgsaddle_irc_position(sess, out.ctypes.data_as(POINTER(c_double)))
        return out.reshape(n, 3), report
    finally:
        lib.rgsaddle_irc_free(sess)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saddle-dir", type=Path, required=True)
    ap.add_argument("--endpoints-dir", type=Path, required=True)
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", default=["01_hcn"])
    ap.add_argument("--kind", choices=["gs2", "morokuma"], default="gs2")
    ap.add_argument("--dx", type=float, default=0.1)
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--model", default="uma-s-1p1")
    ap.add_argument("--task", default="omol")
    args = ap.parse_args()

    lib = load_lib(args.lib)
    calc = uma_calculator(args.model, args.task)
    kind = RGSADDLE_IRC_MOROKUMA if args.kind == "morokuma" else RGSADDLE_IRC_GS2
    rows = []
    for label in args.labels:
        from ase.io import read

        charge, spin = BAKER_CHARGE_SPIN.get(label, DEFAULT_CHARGE_SPIN)
        xyz = args.saddle_dir / f"{label}.xyz"
        if not xyz.is_file():
            raise FileNotFoundError(xyz)
        atoms = read(str(xyz))
        atoms.info["charge"] = charge
        atoms.info["spin"] = spin
        atoms.calc = calc
        masses = atoms.get_masses()
        saddle = atoms.get_positions().copy()
        # Seed from the first atom x-axis; dest Lanczos is on the session
        # when mode is given. Use a random-ish seed along the heavy-atom
        # stretch so from_surface is not required.
        mode = np.zeros_like(saddle)
        mode[0, 0] = 1.0
        cfg = IrcConfig(
            version=Version(1, 0),
            flags=0,
            dx=args.dx,
            force_tol=FMAX,
            max_move=0.2,
            max_inner=10,
            kind=kind,
            direction=RGSADDLE_IRC_FORWARD,
        )
        xf, rf = roll(lib, cfg, atoms, saddle, masses, mode, RGSADDLE_IRC_FORWARD, args.max_steps)
        atoms.set_positions(saddle)
        xr, rr = roll(lib, cfg, atoms, saddle, masses, mode, RGSADDLE_IRC_REVERSE, args.max_steps)
        reac = read_con_positions(args.endpoints_dir / label / "reactant.con")
        prod = read_con_positions(args.endpoints_dir / label / "product.con")
        d_f_r = kabsch_rmsd(xf, reac)
        d_f_p = kabsch_rmsd(xf, prod)
        d_r_r = kabsch_rmsd(xr, reac)
        d_r_p = kabsch_rmsd(xr, prod)
        row = {
            "label": label,
            "kind": args.kind,
            "forward_arc": rf.curvature,
            "reverse_arc": rr.curvature,
            "forward_fmax": rf.max_force,
            "reverse_fmax": rr.max_force,
            "forward_at_min": bool(rf.status),
            "reverse_at_min": bool(rr.status),
            "fwd_to_reactant": d_f_r,
            "fwd_to_product": d_f_p,
            "rev_to_reactant": d_r_r,
            "rev_to_product": d_r_p,
        }
        matched = (d_f_r < d_f_p and d_r_p < d_r_r) or (d_f_p < d_f_r and d_r_r < d_r_p)
        row["matches_baker_reaction"] = bool(matched)
        rows.append(row)
        print(json.dumps(row, indent=2))
    print(json.dumps({"cells": rows}, indent=2))
    return 0 if all(r["matches_baker_reaction"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
