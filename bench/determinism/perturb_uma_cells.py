#!/usr/bin/env python3
"""Seeded perturbed repeats of the UMA cells.

Each cell replays the archived band argv exactly as run_uma_cells.py does,
except that both endpoints are displaced first, so the IDPP/SIDPP band
gprn seeds from them is displaced too. The displacement of one endpoint is
a Gaussian field drawn from random.Random seeded by the SHA-256 of the seed,
the cell and the endpoint role, stripped of rigid motion when no atom is
fixed, and scaled to the RMSD endpoint_scales.py records for that endpoint:
the force tolerance over the endpoint's largest vibrational curvature. One
seed gives the same endpoints on every arm.

The CSV adds the seed, the RMSD and sha256 of each displaced endpoint, the
search time, all oracle calls of the search (for runs that stop short of
convergence), the saddle energy (the highest band image), the IRC saddle
curvature and both IRC bond graphs, and the cell's output directory, so
compare_perturbed.py can match saddles across arms.

usage: perturb_uma_cells.py --gprn BUILD/gprn --scales scales.json --seed N
                            --out DIR --csv FILE [--label L] [--core C]
                            [--cells FILE] [--zenodo DIR] [--prefix ENV]
                            [--only CELL ...]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from run_uma_cells import (
    HERE,
    OVERRIDES,
    argv_path,
    environment,
    parse,
    read_cells,
    rewrite,
    sha256,
)

ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni "
    "Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe"
).split()

ROLES = ("reactant", "product")

COLUMNS = (
    "label,cell,seed,calls,irc,converged,exit_code,band_con_sha256,"
    "irc_record_sha256,search_s,wall_s,saddle_energy,saddle_curvature,"
    "forward_bonds,reverse_bonds,reactant_rmsd,product_rmsd,"
    "reactant_sha256,product_sha256,oracle_calls,out_dir"
).split(",")


@dataclass
class Con:
    lines: list[str]
    rows: list[int]
    positions: list[list[float]]
    numbers: list[int]
    fixed: list[bool]


def read_con(path: Path) -> Con:
    return read_con_lines(path.read_text().splitlines())


def read_con_lines(lines: list[str]) -> Con:
    ntypes = int(lines[6].split()[0])
    counts = [int(x) for x in lines[7].split()[:ntypes]]
    rows, positions, numbers, fixed = [], [], [], []
    i = 9
    for t in range(ntypes):
        symbol = lines[i].split()[0]
        i += 2
        for _ in range(counts[t]):
            fields = lines[i].split()
            rows.append(i)
            positions.append([float(v) for v in fields[:3]])
            numbers.append(ELEMENTS.index(symbol) + 1)
            fixed.append(len(fields) > 3 and fields[3] != "0")
            i += 1
    return Con(lines, rows, positions, numbers, fixed)


def write_con(con: Con, positions: list[list[float]], path: Path) -> None:
    lines = list(con.lines)
    for row, xyz in zip(con.rows, positions):
        rest = lines[row].split()[3:]
        lines[row] = " ".join([*(repr(float(v)) for v in xyz), *rest])
    path.write_text("\n".join(lines) + "\n")


def rigid_motions(positions: list[list[float]]) -> list[list[float]]:
    """3N x 6 translations and infinitesimal rotations about the centroid."""
    n = len(positions)
    centre = [sum(p[k] for p in positions) / n for k in range(3)]
    basis = [[0.0] * 6 for _ in range(3 * n)]
    for i, p in enumerate(positions):
        r = [p[k] - centre[k] for k in range(3)]
        for k in range(3):
            basis[3 * i + k][k] = 1.0
        basis[3 * i + 1][3], basis[3 * i + 2][3] = -r[2], r[1]
        basis[3 * i + 0][4], basis[3 * i + 2][4] = r[2], -r[0]
        basis[3 * i + 0][5], basis[3 * i + 1][5] = -r[1], r[0]
    return basis


def project_out(vector: list[float], basis: list[list[float]]) -> list[float]:
    """Remove the span of the columns of basis from vector (Gram-Schmidt)."""
    columns = [[row[c] for row in basis] for c in range(len(basis[0]))]
    ortho: list[list[float]] = []
    for col in columns:
        v = list(col)
        for q in ortho:
            dot = sum(a * b for a, b in zip(v, q))
            v = [a - dot * b for a, b in zip(v, q)]
        norm = math.sqrt(sum(a * a for a in v))
        if norm > 1e-12 * max(1.0, math.sqrt(sum(a * a for a in col))):
            ortho.append([a / norm for a in v])
    out = list(vector)
    for q in ortho:
        dot = sum(a * b for a, b in zip(out, q))
        out = [a - dot * b for a, b in zip(out, q)]
    return out


def displacement(seed: int, cell: str, role: str, con: Con, rmsd: float):
    key = hashlib.sha256(f"{seed}/{cell}/{role}".encode()).digest()
    rng = random.Random(int.from_bytes(key, "big"))
    n = len(con.numbers)
    field = [rng.gauss(0.0, 1.0) for _ in range(3 * n)]
    for i, fixed in enumerate(con.fixed):
        if fixed:
            field[3 * i : 3 * i + 3] = [0.0, 0.0, 0.0]
    if not any(con.fixed):
        field = project_out(field, rigid_motions(con.positions))
    norm = math.sqrt(sum(v * v for v in field))
    scale = rmsd * math.sqrt(n) / norm
    return [
        [con.positions[i][k] + scale * field[3 * i + k] for k in range(3)]
        for i in range(n)
    ]


def archived_input(root: Path, cell: str, flag: str) -> Path:
    raw = json.loads(argv_path(root, cell).read_text())
    return root / "data" / raw[raw.index(flag) + 1].split("/data/", 1)[1]


def endpoint_paths(root: Path, cell: str) -> dict[str, Path]:
    return {role: archived_input(root, cell, f"--{role}") for role in ROLES}


def band_energy(path: Path) -> str:
    if not path.is_file():
        return ""
    energies = [
        json.loads(line)["energy"]
        for line in path.read_text().splitlines()
        if line.startswith("{") and '"energy"' in line
    ]
    return repr(max(energies)) if energies else ""


def search_fields(log: str) -> dict[str, str]:
    def find(pattern):
        m = re.search(pattern, log, re.M)
        return m.group(1) if m else ""

    return {
        "search_s": find(r"^Search time:\s*([\d.eE+-]+)s"),
        "saddle_curvature": find(r"\bsaddle_curvature=(\S+)"),
        "forward_bonds": find(r"^\s*forward_bonds=(\S*)"),
        "reverse_bonds": find(r"^\s*reverse_bonds=(\S*)"),
        "oracle_calls": find(r"^Oracle time: \S+ \([^,]*, (\d+) calls\)"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gprn", type=Path, required=True)
    ap.add_argument("--scales", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--cells", type=Path, default=HERE / "cells.txt")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--label", default="")
    ap.add_argument(
        "--override",
        nargs=2,
        action="append",
        default=[],
        metavar=("FLAG", "VALUE"),
        help="replace one run_uma_cells OVERRIDES entry",
    )
    ap.add_argument("--core", default="0", help="core to pin to, or none")
    ap.add_argument(
        "--zenodo",
        type=Path,
        default=Path(
            os.environ.get("GPRIDGE_ZENODO_EXTRACT", "/var/tmp/zenodo/extract")
        ),
    )
    ap.add_argument(
        "--prefix",
        type=Path,
        default=Path(
            os.environ.get("GPRIDGE_TORCH_PREFIX", Path.cwd() / ".pixi/envs/scalapack")
        ),
    )
    args = ap.parse_args()

    gprn = args.gprn.resolve()
    canonical = read_cells(args.cells)
    cells = args.only if args.only else canonical
    if len(set(cells)) != len(cells) or not set(cells).issubset(canonical):
        ap.error("--only must contain unique cells from --cells")
    scales = json.loads(args.scales.read_text())["cells"]
    missing = [c for c in cells if c not in scales]
    if missing:
        ap.error(f"no scale for {missing}")
    args.out = args.out.resolve()
    args.csv = args.csv.resolve()
    root = args.zenodo.resolve()
    if args.out.exists() or args.csv.exists():
        ap.error("output directory and CSV must be new paths")
    for flag, value in args.override:
        if not flag.startswith("--"):
            ap.error(f"override flag must start with --: {flag}")
        OVERRIDES[flag] = value
    env = environment(gprn, args.prefix.resolve())
    args.out.mkdir(parents=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("x", newline="") as stream:
        csv.writer(stream).writerow(COLUMNS)
    for cell in cells:
        out_dir = args.out / cell
        out_dir.mkdir(parents=True)
        inputs, achieved = {}, {}
        for role, path in endpoint_paths(root, cell).items():
            con = read_con(path)
            moved = displacement(args.seed, cell, role, con, scales[cell][role]["rmsd"])
            inputs[role] = out_dir / f"{role}.con"
            write_con(con, moved, inputs[role])
            n = len(moved)
            achieved[role] = math.sqrt(
                sum(
                    (moved[i][k] - con.positions[i][k]) ** 2
                    for i in range(n)
                    for k in range(3)
                )
                / n
            )
        argv = rewrite(json.loads(argv_path(root, cell).read_text()), root, out_dir)
        for role in ROLES:
            argv[argv.index(f"--{role}") + 1] = str(inputs[role])
        pin = ["taskset", "-c", args.core] if args.core != "none" else []
        cmd = ["setarch", "-R", *pin, str(gprn), *argv]
        (out_dir / "cmd.json").write_text(json.dumps(cmd, indent=2))
        t0 = time.monotonic()
        with open(out_dir / "gprn.log", "w") as log:
            rc = subprocess.run(
                cmd, cwd=out_dir, env=env, stdout=log, stderr=subprocess.STDOUT
            ).returncode
        wall = time.monotonic() - t0
        text = (out_dir / "gprn.log").read_text(errors="replace")
        got = {**parse(text), **search_fields(text)}
        irc_files = sorted(out_dir.glob("*irc_certificate*.txt"))
        row = {
            "label": args.label,
            "cell": cell,
            "seed": str(args.seed),
            **got,
            "exit_code": str(rc),
            "band_con_sha256": sha256(out_dir / "band.con"),
            "irc_record_sha256": sha256(irc_files[0]) if irc_files else "",
            "wall_s": f"{wall:.1f}",
            "saddle_energy": band_energy(out_dir / "band.con"),
            "reactant_rmsd": f"{achieved['reactant']:.6g}",
            "product_rmsd": f"{achieved['product']:.6g}",
            "reactant_sha256": sha256(inputs["reactant"]),
            "product_sha256": sha256(inputs["product"]),
            "out_dir": str(out_dir),
        }
        print(",".join(row[k] for k in COLUMNS[:11]), flush=True)
        with args.csv.open("a", newline="") as stream:
            csv.writer(stream).writerow([row[k] for k in COLUMNS])
    return 0


if __name__ == "__main__":
    sys.exit(main())
