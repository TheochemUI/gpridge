#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""Cachegrind profile for the PET-MAD d016 MAP-LBFGS HS-SVD fixture."""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone


def repo_root() -> pathlib.Path:
    proc = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    return pathlib.Path(proc.stdout.strip())


def python_site_packages(env_dir: pathlib.Path) -> pathlib.Path:
    candidates = sorted((env_dir / "lib").glob("python3.??/site-packages"))
    if not candidates:
        raise SystemExit(f"site-packages not found under {env_dir / 'lib'}")
    return candidates[-1]


def torch_abi(site_packages: pathlib.Path) -> str:
    version_file = site_packages / "torch" / "version.py"
    if not version_file.exists():
        raise SystemExit(f"torch version file not found: {version_file}")
    match = re.search(
        r"^__version__\s*=\s*['\"]([0-9]+\.[0-9]+)",
        version_file.read_text(),
        re.MULTILINE,
    )
    if match is None:
        raise SystemExit(f"torch ABI version not found in {version_file}")
    return match.group(1)


def runtime_library_path(root: pathlib.Path, pixi_env: str) -> str:
    env_dir = root / ".pixi" / "envs" / pixi_env
    site_packages = python_site_packages(env_dir)
    abi = torch_abi(site_packages)
    dirs = [env_dir / "lib"]
    for rel in ("torch/lib", "metatensor/lib", "vesin/lib"):
        candidate = site_packages / rel
        if candidate.exists():
            dirs.append(candidate)
    for pkg in ("metatensor", "metatomic"):
        candidate = site_packages / pkg / "torch" / f"torch-{abi}" / "lib"
        if candidate.exists():
            dirs.append(candidate)
    return ":".join(str(path) for path in dirs)


def annotate(out_file: pathlib.Path, annot_file: pathlib.Path, summary_file: pathlib.Path) -> None:
    cg_annotate = shutil.which("cg_annotate")
    if cg_annotate is None:
        return
    with annot_file.open("w") as stream:
        subprocess.run([cg_annotate, "--auto=yes", str(out_file)], stdout=stream, check=False)
    proc = subprocess.run(
        [cg_annotate, str(out_file)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    lines = proc.stdout.splitlines()
    with summary_file.open("w") as stream:
        for line in lines[:120]:
            stream.write(line + "\n")


def main() -> int:
    root = repo_root()
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", default=str(root / "build-scalapack-real"))
    parser.add_argument("--pixi-env", default="scalapack")
    parser.add_argument(
        "--out-dir",
        default=str(root / ".pixi/profilers/reports/cachegrind-d016-maplbfgs-hssvd"),
    )
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    valgrind = shutil.which("valgrind")
    if valgrind is None:
        raise SystemExit("valgrind not found on PATH")

    build_dir = pathlib.Path(args.build_dir)
    binary = build_dir / "gprd"
    if not binary.exists():
        raise SystemExit(f"gprd not found: {binary}")

    petmad_dir = root / "bench_data" / "petmad"
    label = args.label or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = pathlib.Path(args.out_dir)
    work_dir = out_dir / f"work_{label}"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    out_file = out_dir / f"cachegrind.out.{label}"
    annot_file = out_dir / f"cachegrind.annot.{label}.txt"
    summary_file = out_dir / f"cachegrind.summary.{label}.txt"
    run_log = out_dir / f"run.{label}.log"

    env = os.environ.copy()
    lib_path = runtime_library_path(root, args.pixi_env)
    env["LD_LIBRARY_PATH"] = lib_path + (
        ":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""
    )
    env["PATH"] = str(root / ".pixi" / "envs" / args.pixi_env / "bin") + (
        ":" + env["PATH"] if env.get("PATH") else ""
    )
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["HDF5_USE_FILE_LOCKING"] = "FALSE"

    cmd = [
        valgrind,
        "--tool=cachegrind",
        "--cache-sim=yes",
        "--branch-sim=no",
        f"--cachegrind-out-file={out_file}",
        str(binary),
        "--pos",
        str(petmad_dir / "d016_pos.con"),
        "--orient",
        str(petmad_dir / "d016_direction.dat"),
        "--config",
        str(petmad_dir / "d016_params.bin"),
        "--potential",
        "metatomic",
        "--model",
        str(petmad_dir / "pet-mad-s-v1.5.0.pt"),
        "--uncertainty-mode",
        "map",
        "--hyperparameter-mode",
        "map_lbfgs",
        "--gp-hssvd",
        "true",
        "--gp-no-output-norm",
        "true",
        "--gp-hssvd-dual-lapack-rrr",
        "true",
        "--dimer-imspe-history-size",
        "0",
        "--dimer-pre-oracle-emd-near-skip",
        "true",
        "--profile-dimer-times",
        "true",
    ]
    with run_log.open("w") as stream:
        proc = subprocess.run(cmd, cwd=work_dir, env=env, stdout=stream, stderr=subprocess.STDOUT)
    annotate(out_file, annot_file, summary_file)
    print(f"run_log={run_log}")
    print(f"cachegrind_out={out_file}")
    print(f"annot={annot_file}")
    print(f"summary={summary_file}")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
