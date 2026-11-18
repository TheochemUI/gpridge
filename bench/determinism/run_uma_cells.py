#!/usr/bin/env python3
"""Serial UMA cells for run-to-run determinism checks.

Each cell replays the archived GPRidge 0.5.0 band argv from the Zenodo
record 10.5281/zenodo.23776354 (results/gpridge-0.5.0-<set>-r1/<set>/<cell>/
band/gprn.argv.json) with the measurement overrides in ``OVERRIDES``. The
oracle is the rgpot UMA arm (uma-s-1p1, omol task; checkpoint sha256
07068e9c76702ca173d13155095f2117c1b327ec228557e64cd2709c777b824a, exported per
cell as the archive's data/uma/<set>_fr/<cell>.pt2 AOTI packages).

One process at a time, pinned to one core, every thread pool at one. The CSV
row records oracle calls to convergence, the IRC label, and the sha256 of
the written band (band.con) and of the IRC certificate record, so two runs
of one binary can be compared byte for byte.

usage: run_uma_cells.py --gprn BUILD/gprn --out DIR --csv FILE
                        [--cells bench/determinism/cells.txt] [--zenodo DIR] [--prefix ENV] [--only CELL ...]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

OVERRIDES = {
    "--converged-force": "0.0514221",
    "--linalg-threads": "1",
    "--kernel-threads": "1",
    "--gp-observation-archive": "off",
    "--max-wall-seconds": "600",
    "--irc-certificate": "true",
}

OUTPUTS = {
    "--output": "band.h5",
    "--write-con": "band.con",
    "--mlflow-store": "mlruns",
    "--oracle-stencil": "oracle-stencil.json",
}

THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TORCH_NUM_THREADS",
)


def read_cells(path: Path) -> list[str]:
    cells = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            if not re.fullmatch(r"[\w.-]+/[\w.-]+", line) or ".." in line.split("/"):
                raise ValueError(f"{path}: invalid cell {line!r}")
            if line in cells:
                raise ValueError(f"{path}: duplicate cell {line}")
            cells.append(line)
    if not cells:
        raise ValueError(f"{path}: no cells")
    return cells


def argv_path(root: Path, cell: str) -> Path:
    suite, name = cell.split("/", 1)
    return (
        root
        / "results"
        / f"gpridge-0.5.0-{suite}-r1"
        / suite
        / name
        / "band"
        / "gprn.argv.json"
    )


def rewrite(argv: list[str], root: Path, out_dir: Path) -> list[str]:
    start = next(i for i, a in enumerate(argv) if a == "gprn" or a.endswith("/gprn"))
    flags = argv[start + 1 :]
    out: list[str] = []
    seen: set[str] = set()
    i = 0
    while i < len(flags):
        flag = flags[i]
        value = flags[i + 1] if i + 1 < len(flags) else None
        if value is not None and flag in OVERRIDES:
            out += [flag, OVERRIDES[flag]]
            seen.add(flag)
            i += 2
        elif value is not None and flag in OUTPUTS:
            out += [flag, str(out_dir / OUTPUTS[flag])]
            i += 2
        elif value is not None and "/data/" in value:
            out += [flag, str(root / "data" / value.split("/data/", 1)[1])]
            i += 2
        else:
            out.append(flag)
            i += 1
    for flag, value in OVERRIDES.items():
        if flag not in seen:
            out += [flag, value]
    return out


def sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse(log: str) -> dict[str, str]:
    calls = re.search(r"Oracle calls \(to convergence\):\s*(\d+)", log)
    irc = re.search(r"^Endpoint connectivity:\s*(.*)$", log, re.M)
    conv = re.search(r"^Converged:\s*(\S+)", log, re.M)
    return {
        "calls": calls.group(1) if calls else "",
        "irc": irc.group(1).strip() if irc else "",
        "converged": conv.group(1) if conv else "",
    }


def environment(gprn: Path, prefix: Path) -> dict[str, str]:
    site = prefix / "lib/python3.12/site-packages"
    libs = [
        gprn.parent,
        gprn.parent / "subprojects/rgpot/CppCore/rgpot/UmaPot",
        prefix / "lib",
        site / "torch/lib",
        site / "metatensor/lib",
        site / "metatensor/torch/torch-2.8/lib",
        site / "metatomic/torch/torch-2.8/lib",
        site / "vesin/lib",
    ]
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(str(p) for p in libs)
    env["RGPOT_ENGINE_PATH"] = str(
        gprn.parent / "subprojects/rgpot/CppCore/rgpot/UmaPot"
    )
    env["HDF5_DISABLE_VERSION_CHECK"] = "1"
    for key in THREAD_VARS:
        env[key] = "1"
    return env


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gprn", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--cells", type=Path, default=HERE / "cells.txt")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--label", default="")
    ap.add_argument("--core", default="0", help="core to pin to, or none")
    ap.add_argument(
        "--max-wall-seconds",
        type=float,
        default=float(OVERRIDES["--max-wall-seconds"]),
        help="shared gprn wall-clock cap in seconds (default: %(default)s)",
    )
    ap.add_argument(
        "--irc-saddle-hessian",
        choices=("measured", "model"),
        default=None,
        help="override --irc-saddle-hessian; default leaves the driver default",
    )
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
    args.out = args.out.resolve()
    args.csv = args.csv.resolve()
    args.zenodo = args.zenodo.resolve()
    if args.out.exists() or args.csv.exists():
        ap.error("output directory and CSV must be new paths")
    if not math.isfinite(args.max_wall_seconds) or args.max_wall_seconds < 0:
        ap.error("--max-wall-seconds must be finite and nonnegative")
    OVERRIDES["--max-wall-seconds"] = f"{args.max_wall_seconds:g}"
    if args.irc_saddle_hessian:
        OVERRIDES["--irc-saddle-hessian"] = args.irc_saddle_hessian
    env = environment(gprn, args.prefix.resolve())
    args.out.mkdir(parents=True)
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    header = "label,cell,calls,irc,converged,exit_code,band_con_sha256,irc_record_sha256,wall_s"
    with args.csv.open("x", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerow(header.split(","))
    for cell in cells:
        out_dir = args.out / cell
        out_dir.mkdir(parents=True)
        raw = json.loads(argv_path(args.zenodo, cell).read_text())
        pin = ["taskset", "-c", args.core] if args.core != "none" else []
        cmd = ["setarch", "-R", *pin, str(gprn), *rewrite(raw, args.zenodo, out_dir)]
        (out_dir / "cmd.json").write_text(json.dumps(cmd, indent=2))
        t0 = time.monotonic()
        with open(out_dir / "gprn.log", "w") as log:
            rc = subprocess.run(
                cmd, cwd=out_dir, env=env, stdout=log, stderr=subprocess.STDOUT
            ).returncode
        wall = time.monotonic() - t0
        text = (out_dir / "gprn.log").read_text(errors="replace")
        got = parse(text)
        irc_files = sorted(out_dir.glob("*irc_certificate*.txt"))
        row = [
            args.label,
            cell,
            got["calls"],
            got["irc"],
            got["converged"],
            str(rc),
            sha256(out_dir / "band.con"),
            sha256(irc_files[0]) if irc_files else "",
            f"{wall:.1f}",
        ]
        print(",".join(row), flush=True)
        with args.csv.open("a", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerow(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
