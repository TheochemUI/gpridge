#!/usr/bin/env python3
"""Run the registered true-force secant campaign serially."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path


def host_identifier() -> str:
    token = (
        Path(__file__).resolve().parent / "host.uuid"
    ).read_text().strip()
    return hashlib.sha256(token.encode()).hexdigest()


CELLS = (
    "01_hcn",
    "03_h2co",
    "14_vinyl_alcohol",
    "17_claisen",
    "19_hnccs",
    "25_hcnh2",
)
SPECIAL = {"03_h2co", "17_claisen"}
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
SECANT_FLAGS = {
    "check": ("--secant-hessian-consistency",),
    "mean": ("--secant-quadratic-mean",),
    "seed": ("--secant-seed-curvature",),
    "all": (
        "--secant-hessian-consistency",
        "--secant-quadratic-mean",
        "--secant-seed-curvature",
    ),
}
COUNTERS = (
    "Secant pairs accepted",
    "Secant pairs rejected",
    "Secant HVP calls",
    "Secant Hessian-consistency rejections",
    "Secant quadratic-mean uses",
)
THREAD_VARS = (
    "BLIS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
FIELDS = (
    "run_order run_id host_id system driver seed revision build arm "
    "method secant_pairs_accepted secant_pairs_rejected secant_hvp_calls "
    "secant_consistency_rejections secant_mean_uses true_force_calls "
    "neb_calls dimer_calls prfo_calls certificate_calls index_calls "
    "validation_calls converged certified stop_reason final_max_true_force "
    "saddle_index energy lowest_curvature wall_s timeout exit_code "
    "band_sha256 certificate_sha256 endpoint_connectivity forward_bonds "
    "reverse_bonds"
).split()


@dataclass(frozen=True)
class Arm:
    build: str
    name: str
    method: str

    @property
    def label(self) -> str:
        return f"{self.build}-{self.name}-{self.method}"


def sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def value(text: str, pattern: str, default: str = "") -> str:
    matches = re.findall(pattern, text, re.MULTILINE)
    return matches[-1].strip() if matches else default


def argv_path(root: Path, cell: str) -> Path:
    return (
        root
        / "results"
        / "gpridge-0.5.0-baker-r1"
        / "baker"
        / cell
        / "band"
        / "gprn.argv.json"
    )


def replace_pair(args: list[str], flag: str, replacement: str) -> None:
    if flag in args:
        args[args.index(flag) + 1] = replacement
    else:
        args.extend((flag, replacement))


def rewrite(
    raw: list[str], root: Path, out_dir: Path, seed: int, arm: Arm
) -> list[str]:
    start = next(
        i for i, item in enumerate(raw) if item == "gprn" or item.endswith("/gprn")
    )
    flags = raw[start + 1 :]
    out: list[str] = []
    i = 0
    while i < len(flags):
        flag = flags[i]
        item = flags[i + 1] if i + 1 < len(flags) else None
        if item is not None and flag in OVERRIDES:
            out.extend((flag, OVERRIDES[flag]))
            i += 2
        elif item is not None and flag in OUTPUTS:
            out.extend((flag, str(out_dir / OUTPUTS[flag])))
            i += 2
        elif item is not None and "/data/" in item:
            out.extend((flag, str(root / "data" / item.split("/data/", 1)[1])))
            i += 2
        else:
            out.append(flag)
            i += 1
    for flag, replacement in OVERRIDES.items():
        replace_pair(out, flag, replacement)
    replace_pair(out, "--seed", str(seed))
    if "--use-mmf" in out and out[out.index("--use-mmf") + 1].lower() != "false":
        raise ValueError("archived --use-mmf value is not false")
    if arm.name != "off":
        for flag in SECANT_FLAGS[arm.name]:
            out.extend((flag, "true"))
        out.extend(("--secant-hessian-method", arm.method))
    return out


def environment(binary: Path, prefix: Path) -> dict[str, str]:
    site = prefix / "lib/python3.12/site-packages"
    libs = (
        binary.parent,
        binary.parent / "subprojects/rgpot/CppCore/rgpot/UmaPot",
        prefix / "lib",
        site / "torch/lib",
        site / "metatensor/lib",
        site / "metatensor/torch/torch-2.8/lib",
        site / "metatomic/torch/torch-2.8/lib",
        site / "vesin/lib",
    )
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ":".join(str(path) for path in libs)
    env["RGPOT_ENGINE_PATH"] = str(
        binary.parent / "subprojects/rgpot/CppCore/rgpot/UmaPot"
    )
    env["OPENBLAS_CORETYPE"] = "Haswell"
    for key in tuple(env):
        if key.endswith("_NUM_THREADS"):
            env[key] = "1"
    for key in THREAD_VARS:
        env[key] = "1"
    return env


def arms(cell: str) -> list[Arm]:
    result = [Arm("A", "off", "none"), Arm("B", "off", "none")]
    for method in ("bofill",):
        result.extend(Arm("B", name, method) for name in SECANT_FLAGS)
    if cell in SPECIAL:
        for method in ("bfgs", "sr1"):
            result.extend(Arm("B", name, method) for name in SECANT_FLAGS)
    return result


def band_energy(path: Path) -> tuple[str, str]:
    """Return (energy text, status).

    A JSON null energy is null_band_energy, the same label campaign_v31
    records. A missing file or no numeric energy is missing_band_energy.
    """
    if not path.is_file():
        return "", "missing_band_energy"
    energies = []
    saw_null = False
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("{") and '"energy"' in line:
            try:
                value = json.loads(line)["energy"]
            except (ValueError, KeyError, json.JSONDecodeError):
                continue
            if value is None:
                saw_null = True
                continue
            try:
                energies.append(float(value))
            except (TypeError, ValueError):
                continue
    if saw_null:
        return "", "null_band_energy"
    if not energies:
        return "", "missing_band_energy"
    return repr(max(energies)), "ok"


def record_band(parsed: dict[str, str], path: Path) -> str:
    """Store the band energy. A timeout keeps its stop reason."""
    value, status = band_energy(path)
    if parsed.get("timeout") != "1" and status != "ok":
        parsed["stop_reason"] = status
    return value


def parse(text: str, wall: float, returncode: int) -> dict[str, str]:
    breakdown = re.search(
        r"Oracle calls \(to convergence\):\s*(\d+)\s*"
        r"\(endpoints=(\d+), initial=(\d+), outer=(\d+), dimer=(\d+), "
        r"certificate=(\d+), transition=(\d+)\)",
        text,
    )
    total = value(text, r"^Oracle calls \(with validation\):\s*(\d+)")
    validation = value(
        text, r"^Oracle calls \(with validation\):.*\(validation=(\d+)\)", "0"
    )
    prfo = value(text, r"^P-RFO oracle calls:\s*(\d+)", "0")
    index_calls = value(text, r"^Index test oracle calls:\s*(\d+)", "0")
    timeout = "1" if "wall-clock limit reached" in text else "0"
    converged = value(text, r"^Converged:\s*(.+)$")
    certified = value(text, r"^Certified:\s*([^\s]+)")
    if timeout == "1":
        stop = "timeout"
    elif returncode != 0:
        stop = "error"
    elif converged.startswith("yes") and certified == "certified":
        stop = "certified"
    elif "index" in converged:
        stop = "index"
    else:
        stop = "not-converged"
    counters = {
        name: value(text, rf"^{re.escape(name)}:\s*(\d+)", "0")
        for name in COUNTERS
    }
    if breakdown:
        groups = [int(item) for item in breakdown.groups()]
        to_convergence = groups[0]
        neb = groups[1] + groups[2] + groups[3] + groups[6]
        dimer = groups[4]
        certificate = groups[5]
    else:
        to_convergence = neb = dimer = certificate = 0
    if total:
        all_calls = int(total) + int(prfo) + int(index_calls)
    else:
        all_calls = to_convergence + int(validation) + int(prfo) + int(index_calls)
    lowest = value(text, r"^Saddle curvature \(eV/AA\^2\):\s*(\S+)")
    if not lowest:
        lowest = value(
            text,
            r"^Climbing-image index certificate:.*\bc1=(\S+)",
        )
    saddle_index = value(text, r"^\[irc\] measured saddle hessian: negative=(\d+)")
    if not saddle_index:
        saddle_index = value(text, r"^Vibrational index gate: negative=(\d+)")
    endpoint = value(text, r"^Endpoint connectivity:\s*(.+)$")
    return {
        "secant_pairs_accepted": counters["Secant pairs accepted"],
        "secant_pairs_rejected": counters["Secant pairs rejected"],
        "secant_hvp_calls": counters["Secant HVP calls"],
        "secant_consistency_rejections": counters[
            "Secant Hessian-consistency rejections"
        ],
        "secant_mean_uses": counters["Secant quadratic-mean uses"],
        "true_force_calls": "" if timeout == "1" else str(all_calls),
        "neb_calls": "" if timeout == "1" else str(neb),
        "dimer_calls": "" if timeout == "1" else str(dimer),
        "prfo_calls": "" if timeout == "1" else prfo,
        "certificate_calls": "" if timeout == "1" else str(certificate),
        "index_calls": "" if timeout == "1" else index_calls,
        "validation_calls": "" if timeout == "1" else validation,
        "converged": converged,
        "certified": certified,
        "stop_reason": stop,
        "final_max_true_force": value(text, r"^True force \(eV/A\):\s*(\S+)"),
        "saddle_index": saddle_index,
        "lowest_curvature": lowest,
        "wall_s": f"{wall:.6f}",
        "timeout": timeout,
        "exit_code": str(returncode),
        "endpoint_connectivity": endpoint,
        "forward_bonds": value(text, r"^\s*forward_bonds=(\S*)"),
        "reverse_bonds": value(text, r"^\s*reverse_bonds=(\S*)"),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-gprn", type=Path, required=True)
    parser.add_argument("--candidate-gprn", type=Path, required=True)
    parser.add_argument("--base-revision", required=True)
    parser.add_argument("--candidate-revision", required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--continue-campaign", action="store_true")
    args = parser.parse_args()
    if args.out.exists() and not args.continue_campaign:
        parser.error("--out must be a new path")
    if not args.out.exists() and args.continue_campaign:
        parser.error("--continue-campaign requires an existing output path")
    args.out.mkdir(parents=True, exist_ok=args.continue_campaign)
    binaries = {
        "A": args.base_gprn.resolve(),
        "B": args.candidate_gprn.resolve(),
    }
    revisions = {"A": args.base_revision, "B": args.candidate_revision}
    envs = {
        build: environment(binary, args.prefix.resolve())
        for build, binary in binaries.items()
    }
    archive = args.archive.resolve()
    rows_path = args.out / "raw.csv"
    order_path = args.out / "order.csv"
    completed: set[str] = set()
    if args.continue_campaign:
        with rows_path.open(newline="") as stream:
            completed = {row["run_id"] for row in csv.DictReader(stream)}
    else:
        with rows_path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
        with order_path.open("x", newline="") as stream:
            csv.writer(stream).writerow(
                ("run_order", "run_id", "system", "seed", "build", "arm", "method")
            )
    run_order = 0
    for seed in range(6):
        for cell in CELLS:
            choices = arms(cell)
            shift = seed % len(choices)
            choices = choices[shift:] + choices[:shift]
            raw = json.loads(argv_path(archive, cell).read_text())
            for arm in choices:
                run_order += 1
                run_id = f"{run_order:04d}-{cell}-s{seed}-{arm.label}"
                out_dir = args.out / "runs" / run_id
                if run_id in completed:
                    continue
                preserved = out_dir.is_dir() and (out_dir / "gprn.log").is_file()
                out_dir.mkdir(parents=True, exist_ok=preserved)
                command = [
                    "setarch",
                    "-R",
                    "taskset",
                    "-c",
                    "0",
                    str(binaries[arm.build]),
                    *rewrite(raw, archive, out_dir, seed, arm),
                ]
                if preserved:
                    returncode = -1
                    wall = float(
                        value(
                            (out_dir / "gprn.log").read_text(errors="replace"),
                            r"^Elapsed time:\s*(\S+)s",
                            "0",
                        )
                    )
                else:
                    (out_dir / "command.json").write_text(
                        json.dumps(command, indent=2)
                    )
                    with order_path.open("a", newline="") as stream:
                        csv.writer(stream).writerow(
                            (
                                run_order,
                                run_id,
                                cell,
                                seed,
                                arm.build,
                                arm.name,
                                arm.method,
                            )
                        )
                    started = time.monotonic()
                    with (out_dir / "gprn.log").open("w") as log:
                        returncode = subprocess.run(
                            command,
                            cwd=out_dir,
                            env=envs[arm.build],
                            stdout=log,
                            stderr=subprocess.STDOUT,
                        ).returncode
                    wall = time.monotonic() - started
                text = (out_dir / "gprn.log").read_text(errors="replace")
                certificates = sorted(out_dir.glob("*irc_certificate*.txt"))
                parsed = parse(text, wall, returncode)
                energy = record_band(parsed, out_dir / "band.con")
                row = {
                    "run_order": str(run_order),
                    "run_id": run_id,
                    "host_id": host_identifier(),
                    "system": cell,
                    "driver": "gprn",
                    "seed": str(seed),
                    "revision": revisions[arm.build],
                    "build": arm.build,
                    "arm": arm.name,
                    "method": arm.method,
                    **parsed,
                    "energy": energy,
                    "band_sha256": sha256(out_dir / "band.con"),
                    "certificate_sha256": (
                        sha256(certificates[0]) if certificates else ""
                    ),
                }
                with rows_path.open("a", newline="") as stream:
                    csv.DictWriter(stream, fieldnames=FIELDS).writerow(row)
                print(
                    f"{run_order:04d} {cell} seed={seed} {arm.label} "
                    f"{row['stop_reason']} calls={row['true_force_calls']}",
                    flush=True,
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
