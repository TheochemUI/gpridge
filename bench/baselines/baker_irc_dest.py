#!/usr/bin/env python3
"""Drive dest rgsaddle IrcSession on Baker cells with uma-s-1p1 omol.

The surface is the same calculator the Baker endpoint relaxer uses.
The stepper is dest: librgsaddle IrcSession (GS2 and Morokuma) through
the C ABI. Each branch is Kabsch-RMSD'd against endpoints-uma.

Charge and spin come from BAKER_CHARGE_SPIN. fmax is the Baker
production value 0.0514221 eV/A.

Usage::

  python baker_irc_dest.py \\
      --saddle-dir bench_data/baker/reference_saddles \\
      --endpoints-dir bench_data/baker/endpoints-uma \\
      --lib /path/to/librgsaddle.so \\
      --labels 01_hcn 03_h2co --kind both

  python baker_irc_dest.py --lib /path/to/librgsaddle.so --self-test
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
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
KIND_CODE = {"gs2": RGSADDLE_IRC_GS2, "morokuma": RGSADDLE_IRC_MOROKUMA}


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
    lib.rgsaddle_irc_create.restype = c_void_p
    lib.rgsaddle_irc_create.argtypes = [
        POINTER(IrcConfig),
        c_int64,
        POINTER(c_double),
        POINTER(c_double),
        POINTER(c_double),
    ]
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
    lib.rgsaddle_irc_reset.restype = c_int32
    lib.rgsaddle_irc_reset.argtypes = [c_void_p]
    lib.rgsaddle_irc_free.argtypes = [c_void_p]
    return lib


def read_con_positions(path: Path) -> np.ndarray:
    from ase.io import read

    return read(str(path)).get_positions()


def make_surface(eval_eg, n_calls: dict):
    """eval_eg(pos_n3) -> (energy, grad_3n). n_images is always 1."""

    def _cb(_user, req_p):
        req = req_p.contents
        n = int(req.n_atoms)
        pos = np.ctypeslib.as_array(req.positions, shape=(n * 3,)).copy()
        e, g = eval_eg(pos)
        n_calls["n"] = int(n_calls.get("n", 0)) + 1
        req.energies[0] = float(e)
        gout = np.ctypeslib.as_array(req.gradients, shape=(n * 3,))
        gout[:] = np.asarray(g, dtype=np.float64).reshape(-1)
        return RGSADDLE_OK

    return SurfaceFn(_cb)


def roll(lib, cfg, eval_eg, n_atoms, saddle, masses, seed, direction: int,
         max_steps: int, from_surface: bool = True):
    x = np.ascontiguousarray(np.asarray(saddle, dtype=np.float64).reshape(-1))
    m = np.ascontiguousarray(np.asarray(masses, dtype=np.float64).reshape(-1))
    md = np.ascontiguousarray(np.asarray(seed, dtype=np.float64).reshape(-1))
    cfg.direction = direction
    n_calls = {"n": 0}
    surf = make_surface(eval_eg, n_calls)
    if from_surface:
        sess = lib.rgsaddle_irc_create_from_surface(
            ctypes.byref(cfg),
            int(n_atoms),
            x.ctypes.data_as(POINTER(c_double)),
            m.ctypes.data_as(POINTER(c_double)),
            md.ctypes.data_as(POINTER(c_double)),
            surf,
            None,
        )
    else:
        sess = lib.rgsaddle_irc_create(
            ctypes.byref(cfg),
            int(n_atoms),
            x.ctypes.data_as(POINTER(c_double)),
            m.ctypes.data_as(POINTER(c_double)),
            md.ctypes.data_as(POINTER(c_double)),
        )
    if not sess:
        raise RuntimeError("rgsaddle_irc_create returned NULL")
    report = Report()
    steps = 0
    try:
        for _ in range(max_steps):
            rc = lib.rgsaddle_irc_step(sess, surf, None, ctypes.byref(report))
            if rc != RGSADDLE_OK:
                raise RuntimeError(f"irc_step rc={rc}")
            steps += 1
            if report.status == 1:
                break
        out = np.zeros(int(n_atoms) * 3, dtype=np.float64)
        lib.rgsaddle_irc_position(sess, out.ctypes.data_as(POINTER(c_double)))
        energy, _g = eval_eg(out)
        return {
            "positions": out.reshape(int(n_atoms), 3).copy(),
            "arc": float(report.curvature),
            "energy": float(energy),
            "fmax": float(report.max_force),
            "at_minimum": bool(report.status),
            "outer_steps": steps,
            "inner_steps": int(report.iteration),
            "calls": int(n_calls["n"]) + 1,
        }
    finally:
        lib.rgsaddle_irc_free(sess)


def analytic_well(pos):
    t = float(pos[0])
    e = (t * t - 1.0) ** 2
    g = np.zeros_like(pos, dtype=np.float64)
    g[0] = 4.0 * t * (t * t - 1.0)
    return e, g


def self_test(lib) -> int:
    """C ABI on the two-atom analytic well. No UMA."""
    saddle = np.zeros(6, dtype=np.float64)
    masses = np.array([1.0, 1.0], dtype=np.float64)
    mode = np.zeros(6, dtype=np.float64)
    mode[0] = 1.0
    failed = 0
    for kind_name, kind in KIND_CODE.items():
        cfg = IrcConfig(
            version=Version(1, 0),
            flags=0,
            dx=0.15,
            force_tol=0.05,
            max_move=0.2,
            max_inner=10,
            kind=kind,
            direction=RGSADDLE_IRC_FORWARD,
        )
        fwd = roll(
            lib, cfg, analytic_well, 2, saddle, masses, mode,
            RGSADDLE_IRC_FORWARD, 40, from_surface=False,
        )
        rev = roll(
            lib, cfg, analytic_well, 2, saddle, masses, mode,
            RGSADDLE_IRC_REVERSE, 40, from_surface=False,
        )
        xf, xr = float(fwd["positions"][0, 0]), float(rev["positions"][0, 0])
        ok = (
            xf * xr < 0.0
            and abs(abs(xf) - 1.0) < 0.25
            and abs(abs(xr) - 1.0) < 0.25
            and fwd["at_minimum"]
            and rev["at_minimum"]
            and fwd["energy"] < 0.1
            and rev["energy"] < 0.1
        )
        rec = {
            "kind": kind_name,
            "forward_x": xf,
            "reverse_x": xr,
            "forward_energy": fwd["energy"],
            "reverse_energy": rev["energy"],
            "forward_arc": fwd["arc"],
            "reverse_arc": rev["arc"],
            "ok": bool(ok),
        }
        print(json.dumps(rec, indent=2))
        if not ok:
            failed += 1
    # Lanczos kick via create_from_surface on the same well.
    cfg = IrcConfig(
        version=Version(1, 0),
        flags=0,
        dx=0.15,
        force_tol=0.05,
        max_move=0.2,
        max_inner=10,
        kind=RGSADDLE_IRC_GS2,
        direction=RGSADDLE_IRC_FORWARD,
    )
    seed = np.array([1.0, 0.1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    lanc = roll(
        lib, cfg, analytic_well, 2, saddle, masses, seed,
        RGSADDLE_IRC_FORWARD, 40, from_surface=True,
    )
    lanc_ok = abs(lanc["positions"][0, 0]) > 1e-8
    print(json.dumps({
        "kind": "gs2_from_surface",
        "x": float(lanc["positions"][0, 0]),
        "energy": lanc["energy"],
        "ok": bool(lanc_ok),
    }, indent=2))
    if not lanc_ok:
        failed += 1
    print("analytic-well C ABI", "passed" if failed == 0 else "FAILED")
    return 0 if failed == 0 else 1


def assign_baker(fwd_pos, rev_pos, reac, prod):
    d_f_r = kabsch_rmsd(fwd_pos, reac)
    d_f_p = kabsch_rmsd(fwd_pos, prod)
    d_r_r = kabsch_rmsd(rev_pos, reac)
    d_r_p = kabsch_rmsd(rev_pos, prod)
    # A match is one branch in the reactant basin and the other in
    # the product basin, whichever sign the imaginary mode carries.
    crossed = (d_f_r < d_f_p and d_r_p < d_r_r) or (d_f_p < d_f_r and d_r_r < d_r_p)
    return {
        "fwd_to_reactant_A": d_f_r,
        "fwd_to_product_A": d_f_p,
        "rev_to_reactant_A": d_r_r,
        "rev_to_product_A": d_r_p,
        "matches_baker_reaction": bool(crossed),
    }


def run_cell(lib, label, saddle_path, endpoints_dir, calc, kinds, dx, max_steps):
    from ase.io import read

    charge, spin = BAKER_CHARGE_SPIN.get(label, DEFAULT_CHARGE_SPIN)
    atoms = read(str(saddle_path))
    atoms.info["charge"] = charge
    atoms.info["spin"] = spin
    atoms.calc = calc
    masses = atoms.get_masses()
    saddle = atoms.get_positions().copy()
    seed = np.zeros_like(saddle)
    seed[0, 0] = 1.0

    def eval_eg(pos):
        atoms.set_positions(np.asarray(pos).reshape(-1, 3))
        e = float(atoms.get_potential_energy())
        g = -atoms.get_forces().reshape(-1)
        return e, g

    reac = read_con_positions(endpoints_dir / label / "reactant.con")
    prod = read_con_positions(endpoints_dir / label / "product.con")
    rows = []
    for kind_name in kinds:
        cfg = IrcConfig(
            version=Version(1, 0),
            flags=0,
            dx=dx,
            force_tol=FMAX,
            max_move=0.2,
            max_inner=10,
            kind=KIND_CODE[kind_name],
            direction=RGSADDLE_IRC_FORWARD,
        )
        atoms.set_positions(saddle)
        fwd = roll(
            lib, cfg, eval_eg, len(atoms), saddle, masses, seed,
            RGSADDLE_IRC_FORWARD, max_steps, from_surface=True,
        )
        atoms.set_positions(saddle)
        rev = roll(
            lib, cfg, eval_eg, len(atoms), saddle, masses, seed,
            RGSADDLE_IRC_REVERSE, max_steps, from_surface=True,
        )
        rec = {
            "label": label,
            "kind": kind_name,
            "charge": charge,
            "spin": spin,
            "fmax_tol": FMAX,
            "forward": {
                "energy_eV": fwd["energy"],
                "arc": fwd["arc"],
                "fmax": fwd["fmax"],
                "at_minimum": fwd["at_minimum"],
                "outer_steps": fwd["outer_steps"],
                "calls": fwd["calls"],
            },
            "reverse": {
                "energy_eV": rev["energy"],
                "arc": rev["arc"],
                "fmax": rev["fmax"],
                "at_minimum": rev["at_minimum"],
                "outer_steps": rev["outer_steps"],
                "calls": rev["calls"],
            },
        }
        rec.update(assign_baker(fwd["positions"], rev["positions"], reac, prod))
        rows.append(rec)
        print(json.dumps(rec, indent=2), flush=True)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--saddle-dir", type=Path, default=None)
    ap.add_argument("--endpoints-dir", type=Path, default=None)
    ap.add_argument(
        "--lib",
        type=Path,
        default=os.environ.get("RGSADDLE_LIBRARY", "librgsaddle.so"),
    )
    ap.add_argument("--labels", nargs="+", default=["01_hcn", "03_h2co"])
    ap.add_argument(
        "--kind",
        choices=["gs2", "morokuma", "both"],
        default="both",
        help="GS2 is Gonzalez-Schlegel / Sella. Morokuma is the IRCDriver PC.",
    )
    ap.add_argument("--dx", type=float, default=0.1)
    ap.add_argument("--max-steps", type=int, default=80)
    ap.add_argument("--model", default="uma-s-1p1")
    ap.add_argument("--task", default="omol")
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Drive the C ABI on the analytic well. No UMA.",
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    lib = load_lib(args.lib)
    if args.self_test:
        return self_test(lib)

    if args.saddle_dir is None or args.endpoints_dir is None:
        ap.error("--saddle-dir and --endpoints-dir are required without --self-test")

    kinds = ["gs2", "morokuma"] if args.kind == "both" else [args.kind]
    calc = uma_calculator(args.model, args.task)
    rows = []
    for label in args.labels:
        xyz = args.saddle_dir / f"{label}.xyz"
        if not xyz.is_file():
            raise FileNotFoundError(xyz)
        print(f"=== {label}", flush=True)
        rows.extend(run_cell(
            lib, label, xyz, args.endpoints_dir, calc, kinds, args.dx, args.max_steps,
        ))
    payload = {"cells": rows, "model": args.model, "task": args.task, "fmax": FMAX}
    print(json.dumps(payload, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n")
    return 0 if all(r["matches_baker_reaction"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
