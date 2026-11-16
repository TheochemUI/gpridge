#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Run one gprn band cell from the Zenodo 0.5.0 argv with the canonical overrides.

Only the linalg parallelism (ranks, --linalg-threads) varies between runs.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path

ZENODO = Path(os.environ.get("GPR_ZENODO_EXTRACT", "/var/tmp/zenodo/extract"))
DATA_PREFIX = "/users/home/rog32/wt/gpr_optim_repro/publication-0.5.0-cb4dcae/data"
OVERRIDES = {
    "--converged-force": "0.0514221",
    "--gp-observation-archive": "off",
    "--max-wall-seconds": "1200",
    "--irc-certificate": "true",
    "--kernel-threads": "1",
}
DROP = {"--mlflow-store", "--mlflow-experiment", "--mlflow-run-name", "--mlflow-tag"}


def band_argv(cell_set: str, cell: str) -> list[str]:
    path = (
        ZENODO
        / "results"
        / f"gpridge-0.5.0-{cell_set}-r1"
        / cell_set
        / cell
        / "band"
        / "gprn.argv.json"
    )
    argv = json.loads(path.read_text())
    start = next(i for i, a in enumerate(argv) if a.endswith("/gprn")) + 1
    return argv[start:]


def build_flags(
    cell_set: str, cell: str, threads: int, mode: str | None, out: Path
) -> list[str]:
    raw = band_argv(cell_set, cell)
    pairs: list[tuple[str, str]] = []
    i = 0
    while i < len(raw):
        flag = raw[i]
        if not flag.startswith("--"):
            raise ValueError(f"unexpected token {flag!r} in {cell_set}/{cell}")
        value = raw[i + 1]
        i += 2
        if flag in DROP:
            continue
        value = value.replace(DATA_PREFIX, str(ZENODO / "data"))
        pairs.append((flag, value))
    seen = {f for f, _ in pairs}
    out.mkdir(parents=True, exist_ok=True)
    rewritten = []
    for flag, value in pairs:
        if flag in OVERRIDES:
            value = OVERRIDES[flag]
        elif flag == "--linalg-threads":
            value = str(threads)
        elif flag == "--linalg-mode" and mode:
            value = mode
        elif flag == "--output":
            value = str(out / "band.h5")
        elif flag == "--write-con":
            value = str(out / "band.con")
        elif flag == "--oracle-stencil":
            value = str(out / "oracle-stencil.json")
        rewritten.append((flag, value))
    for flag, value in OVERRIDES.items():
        if flag not in seen:
            rewritten.append((flag, value))
    if "--linalg-threads" not in seen:
        rewritten.append(("--linalg-threads", str(threads)))
    if mode and "--linalg-mode" not in seen:
        rewritten.append(("--linalg-mode", mode))
    flags = [x for pair in rewritten for x in pair]
    for flag, value in rewritten:
        if (
            value.startswith("/")
            and flag not in ("--output", "--write-con", "--oracle-stencil")
            and not Path(value).exists()
        ):
            raise FileNotFoundError(f"{flag} {value}")
    return flags


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gprn", required=True)
    p.add_argument(
        "--set", dest="cell_set", required=True, choices=["baker", "birkholz"]
    )
    p.add_argument("--cell", required=True)
    p.add_argument("--ranks", type=int, default=1)
    p.add_argument("--threads", type=int, default=1, help="--linalg-threads")
    p.add_argument("--mode", default=None, help="--linalg-mode override")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--label", default="")
    p.add_argument("--wrap", default="", help="command prefix, e.g. a profiler")
    args = p.parse_args()

    flags = build_flags(args.cell_set, args.cell, args.threads, args.mode, args.out)
    cmd = shlex.split(args.wrap) + [args.gprn] + flags
    if args.ranks > 1 or os.environ.get("GPR_FORCE_MPIRUN"):
        # Each rank gets args.threads cores; ranks are bound to disjoint cores.
        cmd = [
            "mpirun",
            "--oversubscribe"
            if args.ranks * args.threads > os.cpu_count()
            else "--nooversubscribe",
            "-np",
            str(args.ranks),
            "--bind-to",
            "core",
            "--map-by",
            f"slot:PE={args.threads}",
            "-x",
            "LD_LIBRARY_PATH",
            "-x",
            "RGPOT_ENGINE_PATH",
            "-x",
            "RGSADDLE_LIBRARY",
            "-x",
            "OPENBLAS_CORETYPE",
            "-x",
            "OMP_NUM_THREADS",
            "-x",
            "MKL_NUM_THREADS",
            "-x",
            "OPENBLAS_NUM_THREADS",
            "-x",
            "OMP_PROC_BIND",
            "-x",
            "OMP_PLACES",
        ] + cmd
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    meta = {
        "cell_set": args.cell_set,
        "cell": args.cell,
        "ranks": args.ranks,
        "linalg_threads": args.threads,
        "cores": args.ranks * args.threads,
        "label": args.label,
        "gprn": args.gprn,
        "host": platform.node(),
        "cmd": cmd,
        "start_unix": time.time(),
    }
    (args.out / "cmd.sh").write_text(" ".join(shlex.quote(c) for c in cmd) + "\n")
    t0 = time.monotonic()
    with open(args.out / "gprn.log", "w") as log:
        proc = subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=args.out,
            check=False,
        )
    meta["wall_seconds"] = time.monotonic() - t0
    meta["returncode"] = proc.returncode
    (args.out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"{args.cell_set}/{args.cell} ranks={args.ranks} threads={args.threads} rc={proc.returncode} wall={meta['wall_seconds']:.1f}s"
    )
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
