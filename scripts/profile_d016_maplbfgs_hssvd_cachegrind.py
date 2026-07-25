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
import signal
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import NamedTuple


PARITY_RC = 125


class ProfileMetrics(NamedTuple):
    evals: int | None = None
    accurate_calls: int | None = None
    outer_iters: int | None = None
    internal_wall_s: float | None = None
    endpoint_ev: float | None = None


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


def _last_int(pattern: str, text: str) -> int | None:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    return int(matches[-1]) if matches else None


def _last_float(pattern: str, text: str) -> float | None:
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    return float(matches[-1]) if matches else None


def parse_profile_metrics(text: str) -> ProfileMetrics:
    evals = _last_int(r"total number of image evaluations:\s*([0-9]+)", text)
    if evals is None:
        evals = _last_int(r"Oracle calls:\s*([0-9]+)", text)

    accurate_calls = _last_int(
        r"Accurate potential:\s*[0-9.]+s across ([0-9]+) calls", text
    )
    outer_iters = _last_int(r"Outer relaxation iteration:\s*([0-9]+)", text)
    if outer_iters is None:
        phases = _last_int(
            r"Final convergence obtained after ([0-9]+) relaxation phases", text
        )
        if phases is not None:
            outer_iters = phases - 1

    return ProfileMetrics(
        evals=evals,
        accurate_calls=accurate_calls,
        outer_iters=outer_iters,
        internal_wall_s=_last_float(r"Elapsed time:\s*([0-9.]+)s", text),
        endpoint_ev=_last_float(r"^(-[0-9]+\.[0-9]+)\s*$", text),
    )


def parity_violation(
    metrics: ProfileMetrics,
    *,
    max_evals: int | None,
    max_accurate_calls: int | None,
    max_outer_iters: int | None,
    max_internal_wall_s: float | None,
) -> str | None:
    if (
        max_evals is not None
        and metrics.evals is not None
        and metrics.evals > max_evals
    ):
        return f"evals={metrics.evals} exceeds max_evals={max_evals}"
    if (
        max_accurate_calls is not None
        and metrics.accurate_calls is not None
        and metrics.accurate_calls > max_accurate_calls
    ):
        return (
            f"accurate_calls={metrics.accurate_calls} "
            f"exceeds max_accurate_calls={max_accurate_calls}"
        )
    if (
        max_outer_iters is not None
        and metrics.outer_iters is not None
        and metrics.outer_iters > max_outer_iters
    ):
        return f"outer_iters={metrics.outer_iters} exceeds max_outer_iters={max_outer_iters}"
    if (
        max_internal_wall_s is not None
        and metrics.internal_wall_s is not None
        and metrics.internal_wall_s > max_internal_wall_s
    ):
        return (
            f"internal_wall_s={metrics.internal_wall_s} "
            f"exceeds max_internal_wall_s={max_internal_wall_s}"
        )
    return None


def _read_log(path: pathlib.Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(errors="replace")


def _terminate_process_group(proc: subprocess.Popen[object]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=2.0)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    proc.wait(timeout=5.0)


def run_profile_command(
    cmd: list[str],
    *,
    cwd: pathlib.Path,
    env: dict[str, str],
    run_log: pathlib.Path,
    max_evals: int | None,
    max_accurate_calls: int | None,
    max_outer_iters: int | None,
    max_internal_wall_s: float | None,
    poll_seconds: float,
) -> tuple[int, str | None, ProfileMetrics]:
    with run_log.open("w") as stream:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )
        while proc.poll() is None:
            metrics = parse_profile_metrics(_read_log(run_log))
            reason = parity_violation(
                metrics,
                max_evals=max_evals,
                max_accurate_calls=max_accurate_calls,
                max_outer_iters=max_outer_iters,
                max_internal_wall_s=max_internal_wall_s,
            )
            if reason is not None:
                stream.write(f"parity guard: {reason}\n")
                stream.flush()
                _terminate_process_group(proc)
                return PARITY_RC, reason, parse_profile_metrics(_read_log(run_log))
            time.sleep(poll_seconds)
        rc = proc.returncode

    metrics = parse_profile_metrics(_read_log(run_log))
    reason = parity_violation(
        metrics,
        max_evals=max_evals,
        max_accurate_calls=max_accurate_calls,
        max_outer_iters=max_outer_iters,
        max_internal_wall_s=max_internal_wall_s,
    )
    if reason is not None:
        with run_log.open("a") as stream:
            stream.write(f"parity guard: {reason}\n")
        return PARITY_RC, reason, metrics
    return rc if rc is not None else 1, None, metrics


def annotate(
    out_file: pathlib.Path, annot_file: pathlib.Path, summary_file: pathlib.Path
) -> None:
    if not out_file.exists():
        return
    cg_annotate = shutil.which("cg_annotate")
    if cg_annotate is None:
        return
    with annot_file.open("w") as stream:
        subprocess.run(
            [cg_annotate, "--auto=yes", str(out_file)], stdout=stream, check=False
        )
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir")
    parser.add_argument("--pixi-env", default="scalapack")
    parser.add_argument("--out-dir")
    parser.add_argument("--label", default="")
    parser.add_argument("--max-evals", type=int, default=23)
    parser.add_argument("--max-accurate-calls", type=int, default=26)
    parser.add_argument("--max-outer-iters", type=int, default=12)
    parser.add_argument("--max-internal-wall-s", type=float)
    parser.add_argument("--parity-poll-seconds", type=float, default=1.0)
    return parser


def main() -> int:
    root = repo_root()
    parser = build_parser()
    args = parser.parse_args()

    valgrind = shutil.which("valgrind")
    if valgrind is None:
        raise SystemExit("valgrind not found on PATH")

    build_dir = pathlib.Path(args.build_dir or root / "build-scalapack-real")
    binary = build_dir / "gprd"
    if not binary.exists():
        raise SystemExit(f"gprd not found: {binary}")

    petmad_dir = root / "bench_data" / "petmad"
    label = args.label or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = pathlib.Path(
        args.out_dir or root / ".pixi/profilers/reports/cachegrind-d016-maplbfgs-hssvd"
    )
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
    rc, reason, metrics = run_profile_command(
        cmd,
        cwd=work_dir,
        env=env,
        run_log=run_log,
        max_evals=args.max_evals,
        max_accurate_calls=args.max_accurate_calls,
        max_outer_iters=args.max_outer_iters,
        max_internal_wall_s=args.max_internal_wall_s,
        poll_seconds=args.parity_poll_seconds,
    )
    annotate(out_file, annot_file, summary_file)
    print(f"run_log={run_log}")
    print(f"cachegrind_out={out_file}")
    print(f"annot={annot_file}")
    print(f"summary={summary_file}")
    print(
        "metrics="
        f"evals:{metrics.evals},"
        f"accurate_calls:{metrics.accurate_calls},"
        f"outer_iters:{metrics.outer_iters},"
        f"wall_s:{metrics.internal_wall_s},"
        f"endpoint_eV:{metrics.endpoint_ev}"
    )
    if reason is not None:
        print(f"parity_reason={reason}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
