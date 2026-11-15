# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Export one UMA AOTI package per cell with that cell's charge and spin.

The exporter is rgpot's scripts/export_uma_aoti.py at the pin gpridge
builds against. Packages are not written into the git tree.
"""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

from ase.io import read, write

from cells import assign_splits, load_cells


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--exporter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--geom", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.geom.mkdir(parents=True, exist_ok=True)
    cells = assign_splits(load_cells())
    pending = []
    for cell in cells:
        package = args.out / f"{cell.label}.pt2"
        if package.is_file() and package.stat().st_size > 0:
            continue
        atoms = read(cell.reactant, index=0)
        geometry = args.geom / f"{cell.label}.xyz"
        write(geometry, atoms)
        pending.append((cell, geometry, package))
    if args.jobs != 1:
        raise SystemExit("export one package at a time; the compiler is the host")
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    for cell, geometry, package in pending:
        log = package.with_suffix(".log")
        command = [
            str(args.python),
            str(args.exporter),
            "--atoms",
            str(geometry),
            "--charge",
            str(cell.charge),
            "--spin",
            str(cell.spin),
            "--task",
            "omol",
            "--device",
            "cpu",
            "--model",
            "uma-s-1p1",
            "--molecular-box",
            str(cell.box),
            "--dtype",
            "float32",
            "--label",
            cell.label,
            "--out",
            str(package),
        ]
        print(f"export {cell.label} charge={cell.charge} spin={cell.spin} box={cell.box}", flush=True)
        with log.open("w") as stream:
            completed = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT)
        if completed.returncode != 0 or not package.is_file():
            raise SystemExit(f"{cell.label} export failed; see {log}")


if __name__ == "__main__":
    main()
