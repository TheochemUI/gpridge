#!/usr/bin/env python3
"""Rerun the four Pt OptBench cells on one core and keep every repetition.

The deposit holds one timed search per start. This script replays the
deposited gprn command line of every start in the four cells under
``analysis/periodic/3ddd83b77/campaign``. Pass 0 is a warm-up and is
flagged in the output. Each later pass visits every start once, in an
order drawn from a generator seeded with the pass number, so the
repetitions of one start are spread over the whole run.

Inputs are staged from the OptBench archives the campaign read and are
checked against the digests in each deposited ``command.json``.
Staging reads and writes the eOn files with ASE, as the OptBench runner
does, and sets the standard atomic masses.

Each search runs in its own directory with copies of its inputs, and
every path on its command line is a bare file name, so the logs carry no
host paths. The output directory receives ``pt_rerun_raw.csv`` with one
row per process and ``pt_rerun_host.json`` with the host, the binary and
the library digests. Search logs go to ``--logs``, and each row holds the
digest of its log. Each search log, and the output of this script, opens
with a header of the machine architecture, the processors, the processor
model and the memory, read when the header is written. No header and no
record reads the host name.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CELLS = {
    "heptamer-gp-local": ("heptamer", "gp_local"),
    "heptamer-ci-neb": ("heptamer", "ci_neb"),
    "island-gp-local": ("island", "gp_local"),
    "island-ci-neb": ("island", "ci_neb"),
}
ARCHIVES = {
    "heptamer": (
        "minima.tgz",
        "135c83a17e5a1769182e9a6cdb3ad98657a62a6cd20ef8ae0440e876e24c5e1b",
    ),
    "island": (
        "pt-island-con.tgz",
        "c8dc4a4c1d3a3f4618fa72ff18d50d63f6dae570725a0f0523905d16e8a4cc64",
    ),
}
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
PATH_FLAGS = {
    "--reactant": "reactant.con",
    "--product": "product.con",
    "--config": "potential.toml",
    "--gp-environment-types": "environment-types.txt",
}
OUTPUT_FLAGS = {
    "--output": "band.h5",
    "--write-con": "band.con",
    "--gp-observation-archive": "observations",
}
FIELDS = [
    "sequence",
    "pass",
    "warmup",
    "set",
    "method",
    "start",
    "returncode",
    "elapsed_s",
    "wall_s",
    "calls",
    "converged",
    "certified",
    "barrier_eV",
    "deposit_calls",
    "deposit_barrier_eV",
    "started_utc",
    "log_sha256",
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def stage_con(path: Path) -> bytes:
    import ase.io
    from ase.data import atomic_masses

    atoms = ase.io.read(path, format="eon")
    atoms.set_masses([atomic_masses[number] for number in atoms.numbers])
    buffer = io.StringIO()
    ase.io.write(buffer, atoms, format="eon")
    return buffer.getvalue().encode()


def unpack(optbench: Path, work: Path) -> dict[str, Path]:
    roots = {}
    for case, (name, digest) in ARCHIVES.items():
        archive = optbench / name
        if sha256_file(archive) != digest:
            raise ValueError(f"{archive} does not have the campaign digest {digest}")
        target = work / "optbench" / case
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive) as handle:
            handle.extractall(target, filter="data")
        roots[case] = target
    return roots


def endpoints(case: str, start: str, roots: dict[str, Path]) -> tuple[Path, Path]:
    if case == "heptamer":
        folder = next(roots[case].rglob(f"minima/{start}"))
        return folder / "a.con", folder / "b.con"
    folder = next(path.parent for path in roots[case].rglob("reactant.con"))
    return folder / "reactant.con", folder / f"{start}.con"


def last_float(pattern: str, text: str) -> str:
    found = re.findall(pattern, text, re.M)
    return found[-1] if found else ""


def parse_log(text: str) -> dict:
    return {
        "elapsed_s": last_float(r"^Elapsed time: ([0-9.eE+-]+)s", text),
        "calls": last_float(r"^Oracle calls \(to convergence\): (\d+)", text),
        "converged": last_float(r"^Converged: (\w+)", text),
        "certified": last_float(r"^Certified: (\w+)", text),
        "barrier_eV": last_float(r"^Barrier energy \(eV\): ([0-9.eE+-]+)", text),
    }


def prepare(campaign: Path, optbench: Path, extras: Path, work: Path) -> list[dict]:
    roots = unpack(optbench, work)
    shared = {
        name: (extras / name).read_bytes()
        for name in ("potential.toml", "environment-types.txt")
    }
    jobs = []
    for cell, (case, method) in CELLS.items():
        for folder in sorted((campaign / cell / "starts").iterdir()):
            command = json.loads((folder / "command.json").read_text())
            reactant, product = endpoints(case, folder.name, roots)
            files = {
                "reactant.con": stage_con(reactant),
                "product.con": stage_con(product),
                **shared,
            }
            for name, digest in command["inputs"].items():
                if sha256_bytes(files[name]) != digest:
                    raise ValueError(
                        f"{cell}/{folder.name}/{name} does not match the deposit"
                    )
            inputs = work / "inputs" / cell / folder.name
            inputs.mkdir(parents=True, exist_ok=True)
            for name, data in files.items():
                (inputs / name).write_bytes(data)
            deposit = parse_log((folder / "search.log").read_text())
            jobs.append(
                {
                    "cell": cell,
                    "set": case,
                    "method": method,
                    "start": folder.name,
                    "argv": command["argv"][1:],
                    "inputs": inputs,
                    "deposit_calls": deposit["calls"],
                    "deposit_barrier_eV": deposit["barrier_eV"],
                }
            )
    return jobs


def argv_for(job: dict) -> list[str]:
    args = list(job["argv"])
    for i, flag in enumerate(args[:-1]):
        if flag in PATH_FLAGS:
            args[i + 1] = PATH_FLAGS[flag]
        elif flag in OUTPUT_FLAGS:
            args[i + 1] = OUTPUT_FLAGS[flag]
    return args


def cpu_model() -> str:
    return next(
        line.split(":", 1)[1].strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines()
        if line.startswith("model name")
    )


def ram_gib() -> float:
    meminfo = Path("/proc/meminfo").read_text().splitlines()
    total_kib = int(
        next(line.split()[1] for line in meminfo if line.startswith("MemTotal"))
    )
    return round(total_kib / 1024**2, 1)


def host_header(title: str) -> bytes:
    """Header lines of a log, read now; nproc counts the processors this process may use."""
    lines = [
        title,
        f"uname -m: {platform.machine()}",
        f"nproc: {len(os.sched_getaffinity(0))}",
        f"nproc --all: {os.sysconf('SC_NPROCESSORS_CONF')}",
        f"cpu model: {cpu_model()}",
        f"memory: {ram_gib()} GiB",
        f"kernel: {platform.release()}",
        f"written: {datetime.now(timezone.utc).isoformat(timespec='milliseconds')}",
    ]
    return "".join(f"# {line}\n" for line in lines).encode()


def host_record(gprn: Path, library_path: str, core: int) -> dict:
    libraries = {}
    for folder in library_path.split(os.pathsep):
        for name in (
            "libtorch_cpu.so",
            "libc10.so",
            "libtorch.so",
            "libgpr_optim.so",
            "libmpi.so.40",
        ):
            path = Path(folder) / name
            if path.is_file() and name not in libraries:
                libraries[name] = sha256_file(path)
    return {
        "machine": platform.machine(),
        "cpu_model": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "nproc": len(os.sched_getaffinity(0)),
        "pinned_core": core,
        "ram_gib": ram_gib(),
        "kernel": platform.release(),
        "gprn_sha256": sha256_file(gprn),
        "libraries_sha256": libraries,
        "thread_environment": {name: "1" for name in THREAD_ENV},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--campaign",
        type=Path,
        required=True,
        help="deposit analysis/periodic/3ddd83b77/campaign",
    )
    parser.add_argument(
        "--optbench",
        type=Path,
        required=True,
        help="folder with minima.tgz and pt-island-con.tgz",
    )
    parser.add_argument(
        "--extras",
        type=Path,
        required=True,
        help="folder with potential.toml and environment-types.txt",
    )
    parser.add_argument("--gprn", type=Path, required=True)
    parser.add_argument(
        "--library-path", required=True, help="LD_LIBRARY_PATH for gprn"
    )
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--passes", type=int, default=7)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--core", type=int, default=os.cpu_count() - 1)
    args = parser.parse_args()

    os.sched_setaffinity(0, {args.core})
    print(
        host_header(f"Pt(111) rerun on core {args.core}").decode(), end="", flush=True
    )
    env = dict(
        os.environ,
        LD_LIBRARY_PATH=args.library_path,
        **{name: "1" for name in THREAD_ENV},
    )
    jobs = prepare(args.campaign, args.optbench, args.extras, args.work)
    args.out.mkdir(parents=True, exist_ok=True)
    host = host_record(args.gprn, args.library_path, args.core)
    host.update(
        {
            "passes": args.passes,
            "warmup_passes": args.warmup,
            "order": "numpy.random.default_rng(pass).permutation over the starts of all four cells",
            "searches_per_pass": len(jobs),
            "began_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
    )
    raw = args.out / "pt_rerun_raw.csv"
    sequence = 0
    with raw.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for number in range(args.passes):
            for index in np.random.default_rng(number).permutation(len(jobs)):
                job = jobs[index]
                run = args.work / "runs" / f"pass{number}" / job["cell"] / job["start"]
                shutil.rmtree(run, ignore_errors=True)
                shutil.copytree(job["inputs"], run)
                started = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                tick = time.perf_counter_ns()
                result = subprocess.run(
                    [str(args.gprn), *argv_for(job)],
                    cwd=run,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                wall = (time.perf_counter_ns() - tick) / 1e9
                text = result.stdout.decode(errors="replace")
                log = args.logs / f"pass{number}" / job["cell"] / f"{job['start']}.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                title = f"Pt(111) rerun search, pass {number}, {job['cell']}, start {job['start']}"
                body = host_header(title) + result.stdout
                log.write_bytes(body)
                shutil.rmtree(run, ignore_errors=True)
                writer.writerow(
                    {
                        "sequence": sequence,
                        "pass": number,
                        "warmup": int(number < args.warmup),
                        "set": job["set"],
                        "method": job["method"],
                        "start": job["start"],
                        "returncode": result.returncode,
                        "wall_s": f"{wall:.6f}",
                        "deposit_calls": job["deposit_calls"],
                        "deposit_barrier_eV": job["deposit_barrier_eV"],
                        "started_utc": started,
                        "log_sha256": sha256_bytes(body),
                        **parse_log(text),
                    }
                )
                handle.flush()
                sequence += 1
            print(f"pass {number} done", flush=True)
    host["ended_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (args.out / "pt_rerun_host.json").write_text(json.dumps(host, indent=2) + "\n")


if __name__ == "__main__":
    main()
