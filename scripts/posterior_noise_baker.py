#!/usr/bin/env python3
"""Perturb the GP posterior and record Baker oracle-call spread.

Each cell is the published gprn argv. GPR_POSTERIOR_RELATIVE_NOISE
multiplies the posterior energy and gradient by ``1 ± amplitude``; the
sign sequence is GPR_POSTERIOR_NOISE_SEED. The default amplitude is
1e-12, the rounding of a moderately conditioned kernel solve, not a
tolerance fitted to a reaction.

Usage:
  posterior_noise_baker.py GPRN DATA ARGV_ROOT OUT [seeds...]

DATA holds baker/endpoints-irc and uma/baker24_fr. ARGV_ROOT holds
<cell>/band/gprn.argv.json. One line per run is appended to OUT/summary.tsv.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

AMPLITUDE = "1e-12"
CELLS = (
    "01_hcn",
    "02_hcch",
    "03_h2co",
    "04_ch3o",
    "05_cyclopropyl",
    "06_bicyclobutane",
    "08_formyloxyethyl",
    "09_parentdielsalder",
    "10_tetrazine",
    "11_trans_butadiene",
    "12_ethane_h2_abstraction",
    "13_hf_abstraction",
    "14_vinyl_alcohol",
    "15_hocl",
    "16_h2po4_anion",
    "17_claisen",
    "18_silylene_insertion",
    "19_hnccs",
    "20_hconh3_cation",
    "21_acrolein_rot",
    "22_hconhoh",
    "23_hcn_h2",
    "24_h2cnh",
    "25_hcnh2",
)


def rewrite(argv: list[str], data: Path, cell: str, out: Path) -> list[str]:
    paths = {
        "--reactant": data / "baker" / "endpoints-irc" / cell / "reactant.con",
        "--product": data / "baker" / "endpoints-irc" / cell / "product.con",
        "--model": data / "uma" / "baker24_fr" / f"{cell}.pt2",
        "--output": out / "band.h5",
        "--write-con": out / "band.con",
        "--oracle-stencil": out / "oracle-stencil.json",
        "--gp-observation-archive": out / "obs",
        "--mlflow-store": out / "mlruns",
    }
    cmd: list[str] = []
    i = 0
    while i < len(argv):
        flag = argv[i]
        if flag in paths:
            cmd.extend([flag, str(paths[flag])])
            i += 2
            continue
        cmd.append(flag)
        i += 1
    return cmd


def counts(log: Path) -> tuple[str, str, str, str]:
    search = validation = index = converged = "?"
    if not log.exists():
        return search, validation, index, converged
    for line in log.read_text(errors="replace").splitlines():
        if line.startswith("Oracle calls (to convergence):"):
            search = line.split()[4]
        elif line.startswith("Oracle calls (with validation):"):
            validation = line.split()[4]
        elif line.startswith("Index test oracle calls:"):
            index = line.split()[4]
        elif line.startswith("Converged:"):
            converged = line.split()[1]
    return search, validation, index, converged


def main() -> int:
    if len(sys.argv) < 5:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    gprn, data, argv_root, out_root = map(Path, sys.argv[1:5])
    seeds = [int(s) for s in sys.argv[5:]] or [0, 1, 2, 3, 4, 5]
    prefix = os.environ.get(
        "CONDA_PREFIX",
        str(Path(__file__).resolve().parents[1] / ".pixi" / "envs" / "scalapack"),
    )
    torch_lib = f"{prefix}/lib/python3.12/site-packages/torch/lib"
    base_lib = ":".join(
        [
            str(gprn.resolve().parent),
            f"{prefix}/lib",
            torch_lib,
            f"{prefix}/lib/python3.12/site-packages/metatensor/lib",
            f"{prefix}/lib/python3.12/site-packages/metatensor/torch/torch-2.8/lib",
            f"{prefix}/lib/python3.12/site-packages/metatomic/torch/torch-2.8/lib",
            f"{prefix}/lib/python3.12/site-packages/vesin/lib",
            os.environ.get("LD_LIBRARY_PATH", ""),
        ]
    ).rstrip(":")
    summary = out_root / "summary.tsv"
    out_root.mkdir(parents=True, exist_ok=True)
    if not summary.exists():
        summary.write_text(
            "cell\tseed\tsearch\tvalidation\tindex\tconverged\trc\n"
        )
    for cell in CELLS:
        raw = json.loads(
            (argv_root / cell / "band" / "gprn.argv.json").read_text()
        )
        bin_at = next(
            i
            for i, item in enumerate(raw)
            if str(item).endswith("/gprn") or item == "gprn"
        )
        flags = raw[bin_at + 1 :]
        for seed in seeds:
            dest = out_root / f"s{seed}" / cell
            dest.mkdir(parents=True, exist_ok=True)
            log = dest / "gprn.log"
            cmd = [str(gprn), *rewrite(flags, data, cell, dest)]
            env = os.environ.copy()
            env["GPR_POSTERIOR_RELATIVE_NOISE"] = AMPLITUDE
            env["GPR_POSTERIOR_NOISE_SEED"] = str(seed)
            env["OMP_NUM_THREADS"] = "1"
            env["OPENBLAS_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            env["RAYON_NUM_THREADS"] = "1"
            env["LD_LIBRARY_PATH"] = base_lib
            env["RGSADDLE_LIBRARY"] = os.environ.get(
                "RGSADDLE_LIBRARY",
                "/tmp/deps/rgsaddle/target/release/librgsaddle.so",
            )
            with log.open("w") as handle:
                proc = subprocess.run(
                    cmd,
                    cwd=dest,
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                )
            search, validation, index, converged = counts(log)
            row = (
                f"{cell}\t{seed}\t{search}\t{validation}\t{index}\t"
                f"{converged}\t{proc.returncode}\n"
            )
            with summary.open("a") as handle:
                handle.write(row)
            print(row, end="", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
