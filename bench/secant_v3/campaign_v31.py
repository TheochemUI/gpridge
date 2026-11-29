#!/usr/bin/env python3
"""Run the secant v3.1 full-panel campaign with true ABBA blocks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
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
    "mean": "--secant-quadratic-mean",
    "check": "--secant-hessian-consistency",
    "seed": "--secant-seed-curvature",
}
COUNTERS = {
    "secant_pairs_accepted": "Secant pairs accepted",
    "secant_pairs_rejected": "Secant pairs rejected",
    "secant_hvp_calls": "Secant HVP calls",
    "secant_consistency_rejections":
        "Secant Hessian-consistency rejections",
    "secant_mean_uses": "Secant quadratic-mean uses",
}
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
SESSION_FIELDS = (
    "run_order block_order block_position run_id host_id system "
    "driver seed revision build comparison_arm method executed_arm "
    "status raw_solver_output raw_solver_output_sha256 secant_path_counter "
    "secant_pairs_accepted secant_pairs_rejected secant_hvp_calls "
    "secant_consistency_rejections secant_mean_uses true_force_calls "
    "neb_calls dimer_calls prfo_calls certificate_calls index_calls "
    "validation_calls converged certified stop_reason final_max_true_force "
    "saddle_index energy lowest_curvature wall_s rss_anon_peak_kb "
    "ru_maxrss_kb vmhwm_peak_kb timeout exit_code band_sha256 "
    "certificate_sha256 endpoint_connectivity forward_bonds reverse_bonds "
    "stderr_tail"
).split()


@dataclass(frozen=True)
class Arm:
    name: str
    method: str

    @property
    def label(self) -> str:
        return self.name if self.method == "none" else f"{self.name}-{self.method}"


@dataclass(frozen=True)
class BandEnergy:
    value: str
    status: str


def arms() -> list[Arm]:
    result = [Arm("off", "none")]
    for name in ("mean", "check", "seed"):
        result.extend(Arm(name, method) for method in ("bofill", "bfgs", "sr1"))
    return result


def run_identifier(
    run_order: int,
    cell: str,
    seed: int,
    arm: Arm,
    position: str,
) -> str:
    return (
        f"{run_order:05d}-{cell}-s{seed}-{arm.label}-"
        f"{position}"
    )


def read_journal(path: Path) -> list[dict[str, str]]:
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        row = json.loads(line)
        if set(row) != set(SESSION_FIELDS):
            raise ValueError(f"journal line {number} has different fields")
        rows.append(row)
    return rows


def sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def last(text: str, pattern: str, default: str = "") -> str:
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
    raw: list[str],
    root: Path,
    out_dir: Path,
    seed: int,
    arm: Arm,
) -> list[str]:
    start = next(
        i for i, item in enumerate(raw)
        if item == "gprn" or item.endswith("/gprn")
    )
    source = raw[start + 1:]
    if "--quick" in source:
        raise ValueError("archived arguments unexpectedly contain --quick")
    out: list[str] = []
    i = 0
    while i < len(source):
        flag = source[i]
        item = source[i + 1] if i + 1 < len(source) else None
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
        out.extend((SECANT_FLAGS[arm.name], "true"))
        out.extend(("--secant-hessian-method", arm.method))
    return out


def environment(
    binary: Path,
    prefix: Path,
    memory_probe: Path,
) -> dict[str, str]:
    site = prefix / "lib/python3.12/site-packages"
    libraries = (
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
    env["LD_LIBRARY_PATH"] = ":".join(str(path) for path in libraries)
    env["RGPOT_ENGINE_PATH"] = str(
        binary.parent / "subprojects/rgpot/CppCore/rgpot/UmaPot"
    )
    env["LD_PRELOAD"] = str(memory_probe)
    env["OPENBLAS_CORETYPE"] = "Haswell"
    for key in tuple(env):
        if key.endswith("_NUM_THREADS"):
            env[key] = "1"
    for key in THREAD_VARS:
        env[key] = "1"
    return env


def run_process(
    command: list[str],
    cwd: Path,
    env: dict[str, str],
    stdout_path: Path,
    stderr_path: Path,
) -> tuple[int, float, int]:
    started = time.monotonic()
    with stdout_path.open("w") as stdout, stderr_path.open("w") as stderr:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=stdout,
            stderr=stderr,
        )
        _, status, usage = os.wait4(process.pid, 0)
        code = os.waitstatus_to_exitcode(status)
        process.returncode = code
    wall = time.monotonic() - started
    return code, wall, int(usage.ru_maxrss)


def band_energy(path: Path) -> BandEnergy:
    if not path.is_file():
        return BandEnergy("", "missing_band_energy")
    energies = []
    saw_null = False
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("{") and '"energy"' in line:
            try:
                value = json.loads(line)["energy"]
                if value is None:
                    saw_null = True
                else:
                    energies.append(float(value))
            except (TypeError, ValueError, KeyError, json.JSONDecodeError):
                pass
    if saw_null:
        return BandEnergy("", "null_band_energy")
    if not energies:
        return BandEnergy("", "missing_band_energy")
    return BandEnergy(repr(max(energies)), "ok")


def parse_log(text: str, exit_code: int) -> dict[str, str]:
    counters = {
        field: last(text, rf"^{re.escape(label)}:\s*(\d+)", "0")
        for field, label in COUNTERS.items()
    }
    breakdown = re.search(
        r"Oracle calls \(to convergence\):\s*(\d+)\s*"
        r"\(endpoints=(\d+), initial=(\d+), outer=(\d+), dimer=(\d+), "
        r"certificate=(\d+), transition=(\d+)\)",
        text,
    )
    validation = last(
        text,
        r"^Oracle calls \(with validation\):.*\(validation=(\d+)\)",
        "0",
    )
    total = last(text, r"^Oracle calls \(with validation\):\s*(\d+)")
    prfo = last(text, r"^P-RFO oracle calls:\s*(\d+)", "0")
    index_calls = last(text, r"^Index test oracle calls:\s*(\d+)", "0")
    if breakdown:
        groups = [int(item) for item in breakdown.groups()]
        to_convergence = groups[0]
        neb = groups[1] + groups[2] + groups[3] + groups[6]
        dimer = groups[4]
        certificate = groups[5]
    else:
        to_convergence = neb = dimer = certificate = 0
    all_calls = (
        int(total) + int(prfo) + int(index_calls)
        if total
        else to_convergence + int(validation) + int(prfo) + int(index_calls)
    )
    converged = last(text, r"^Converged:\s*(.+)$")
    certificate_label = last(text, r"^Certified:\s*([^\s]+)")
    saddle_index = last(
        text,
        r"^\[irc\] measured saddle hessian: negative=(\d+)",
    )
    if not saddle_index:
        saddle_index = last(
            text,
            r"^Vibrational index gate: negative=(\d+)",
        )
    lowest = last(text, r"^Saddle curvature \(eV/AA\^2\):\s*(\S+)")
    if not lowest:
        lowest = last(
            text,
            r"^Climbing-image index certificate:.*\bc1=(\S+)",
        )
    if not lowest:
        lowest = last(text, r"\bsaddle_curvature=(\S+)")
    timeout = "1" if "wall-clock limit reached" in text else "0"
    if exit_code != 0:
        stop_reason = "nonzero-exit"
    elif timeout == "1":
        stop_reason = "wall-limit"
    elif certificate_label == "unresolved":
        stop_reason = "unresolved"
    elif saddle_index == "0":
        stop_reason = "index-zero"
    elif (
        converged.startswith("yes")
        and certificate_label in {"yes", "certified"}
        and saddle_index == "1"
    ):
        stop_reason = "certified"
    elif converged.startswith("yes"):
        stop_reason = "certificate-miss"
    else:
        stop_reason = "not-converged"
    calls_available = exit_code == 0 and timeout == "0"
    return {
        **counters,
        "true_force_calls": str(all_calls) if calls_available else "",
        "neb_calls": str(neb) if calls_available else "",
        "dimer_calls": str(dimer) if calls_available else "",
        "prfo_calls": prfo if calls_available else "",
        "certificate_calls": str(certificate) if calls_available else "",
        "index_calls": index_calls if calls_available else "",
        "validation_calls": validation if calls_available else "",
        "converged": converged,
        "certified": certificate_label,
        "stop_reason": stop_reason,
        "final_max_true_force": last(
            text,
            r"^True force \(eV/A\):\s*(\S+)",
        ),
        "saddle_index": saddle_index,
        "lowest_curvature": lowest,
        "timeout": timeout,
        "endpoint_connectivity": last(
            text,
            r"^Endpoint connectivity:\s*(.+)$",
        ),
        "forward_bonds": last(text, r"^\s*forward_bonds=(\S*)"),
        "reverse_bonds": last(text, r"^\s*reverse_bonds=(\S*)"),
    }


def append_journal(path: Path, row: dict[str, str]) -> None:
    payload = (
        json.dumps(
            {field: row[field] for field in SESSION_FIELDS},
            separators=(",", ":"),
        )
        + "\n"
    ).encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_APPEND)
    try:
        written = os.write(descriptor, payload)
        if written != len(payload):
            raise OSError("short atomic journal write")
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def execute(
    *,
    run_order: int,
    block_order: int,
    block_position: str,
    cell: str,
    seed: int,
    build: str,
    binary: Path,
    revision: str,
    comparison_arm: Arm,
    executed_arm: Arm,
    raw: list[str],
    archive: Path,
    root: Path,
    env: dict[str, str],
    machine: str,
) -> dict[str, str]:
    run_id = run_identifier(
        run_order,
        cell,
        seed,
        comparison_arm,
        block_position,
    )
    out_dir = root / "runs" / run_id
    reused = prepare_run_directory(out_dir)
    if reused:
        code, wall, ru_maxrss = read_process_record(out_dir)
    else:
        command = [
            "setarch",
            "-R",
            "taskset",
            "-c",
            "0",
            str(binary),
            *rewrite(raw, archive, out_dir, seed, executed_arm),
        ]
        (out_dir / "command.json").write_text(json.dumps(command, indent=2))
        code, wall, ru_maxrss = run_process(
            command,
            out_dir,
            env,
            out_dir / "stdout.log",
            out_dir / "stderr.log",
        )
        write_process_record(out_dir, code, wall, ru_maxrss)
    text = (out_dir / "stdout.log").read_text(errors="replace")
    stderr = (out_dir / "stderr.log").read_text(errors="replace")
    rss_anon = int(
        last(stderr, r"^Benchmark RssAnon peak kB:\s*(\d+)", "0")
    )
    vmhwm = int(last(stderr, r"^Benchmark VmHWM peak kB:\s*(\d+)", "0"))
    parsed = parse_log(text, code)
    band = band_energy(out_dir / "band.con")
    path_counter = sum(int(parsed[field]) for field in COUNTERS)
    status = classify_status(
        parsed,
        band,
        rss_anon,
        executed_arm.name,
        path_counter,
    )
    certificates = sorted(out_dir.glob("*irc_certificate*.txt"))
    return {
        "run_order": str(run_order),
        "block_order": str(block_order),
        "block_position": block_position,
        "run_id": run_id,
        "host_id": machine,
        "system": cell,
        "driver": "gprn",
        "seed": str(seed),
        "revision": revision,
        "build": build,
        "comparison_arm": comparison_arm.name,
        "method": comparison_arm.method,
        "executed_arm": executed_arm.name,
        "status": status,
        "raw_solver_output": f"runs/{run_id}/stdout.log",
        "raw_solver_output_sha256": sha256(out_dir / "stdout.log"),
        "secant_path_counter": str(path_counter),
        **parsed,
        "energy": band.value,
        "wall_s": f"{wall:.6f}",
        "rss_anon_peak_kb": str(rss_anon),
        "ru_maxrss_kb": str(ru_maxrss),
        "vmhwm_peak_kb": str(vmhwm),
        "exit_code": str(code),
        "band_sha256": sha256(out_dir / "band.con"),
        "certificate_sha256": (
            sha256(certificates[0]) if certificates else ""
        ),
        "stderr_tail": stderr[-2048:].replace("\x00", ""),
    }


def classify_status(
    parsed: dict[str, str],
    band: BandEnergy,
    rss_anon: int,
    arm_name: str,
    path_counter: int,
) -> str:
    """Label a wall-clock timeout before a null band energy."""
    if parsed["timeout"] == "1":
        status = "timeout"
    elif band.status != "ok":
        status = band.status
    elif rss_anon <= 0:
        status = "memory_probe_missing"
    elif arm_name != "off" and path_counter <= 0:
        status = "secant_path_not_run"
    else:
        status = parsed["stop_reason"]
    parsed["stop_reason"] = status
    return status


def prepare_run_directory(out_dir: Path) -> bool:
    """Return True when a finished run is reused.

    process.json is written only after the process returns. Logs without
    that record are an interrupted run: the directory is deleted and the
    run is repeated, so a stale band cannot sit next to a new log. A
    finished run has both logs and process.json. A path that exists and
    is not a directory is an error.
    """
    logs = (out_dir / "stdout.log", out_dir / "stderr.log")
    if (
        out_dir.is_dir()
        and (out_dir / "process.json").is_file()
        and all(path.is_file() for path in logs)
    ):
        return True
    if out_dir.exists():
        if not out_dir.is_dir():
            raise FileExistsError(f"{out_dir} exists and is not a directory")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    return False


def write_process_record(
    out_dir: Path, code: int, wall: float, ru_maxrss: int
) -> None:
    payload = json.dumps(
        {"exit_code": code, "wall_s": wall, "ru_maxrss_kb": ru_maxrss}
    )
    path = out_dir / "process.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(payload)
    os.replace(temporary, path)


def read_process_record(out_dir: Path) -> tuple[int, float, int]:
    path = out_dir / "process.json"
    if not path.is_file():
        return -1, 0.0, 0
    data = json.loads(path.read_text())
    return int(data["exit_code"]), float(data["wall_s"]), int(data["ru_maxrss_kb"])


def binary_source_commit(binary: Path) -> str:
    """HEAD of the source tree meson recorded next to this binary."""
    info = binary.resolve().parent / "meson-info" / "meson-info.json"
    if not info.is_file():
        raise SystemExit(
            f"candidate binary {binary} has no meson-info/meson-info.json; "
            "cannot check its source commit"
        )
    try:
        source = json.loads(info.read_text())["directories"]["source"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise SystemExit(
            f"candidate binary {binary} meson-info has no source directory"
        ) from error
    result = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        text=True,
        capture_output=True,
    )
    commit = result.stdout.strip()
    if result.returncode != 0 or not commit:
        raise SystemExit(f"candidate source {source} is not a git checkout")
    return commit


def resolve_revision(revision: str, binary: Path | None = None) -> str:
    """Return the commit object named by revision, or fail.

    When binary is set, that commit must be the source HEAD meson recorded
    beside the candidate binary.
    """
    result = subprocess.run(
        [
            "git",
            "-C",
            str(Path(__file__).resolve().parent),
            "rev-parse",
            "--verify",
            f"{revision}^{{commit}}",
        ],
        text=True,
        capture_output=True,
    )
    resolved = result.stdout.strip()
    if result.returncode != 0 or not resolved:
        raise SystemExit(f"revision is not a commit object: {revision}")
    if binary is not None:
        built = binary_source_commit(binary)
        if built != resolved:
            raise SystemExit(
                f"candidate revision {resolved} does not match "
                f"the source commit {built} of {binary}"
            )
    return resolved


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-a", type=Path, required=True)
    parser.add_argument("--base-a2", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--base-revision", required=True)
    parser.add_argument("--candidate-revision", required=True)
    parser.add_argument("--memory-probe", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.out.exists() and not args.resume:
        parser.error("--out must be a new path")
    if not args.out.exists() and args.resume:
        parser.error("--resume requires an existing output path")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    binaries = {
        "A": args.base_a.resolve(),
        "A2": args.base_a2.resolve(),
        "B": args.candidate.resolve(),
    }
    try:
        base_revision = resolve_revision(args.base_revision)
        candidate_revision = resolve_revision(
            args.candidate_revision, args.candidate
        )
    except SystemExit as error:
        parser.error(str(error))
    revisions = {
        "A": base_revision,
        "A2": base_revision,
        "B": candidate_revision,
    }
    prefix = args.prefix.resolve()
    memory_probe = args.memory_probe.resolve()
    envs = {
        build: environment(binary, prefix, memory_probe)
        for build, binary in binaries.items()
    }
    archive = args.archive.resolve()
    journal = args.out / "journal.jsonl"
    if args.resume:
        preflight = json.loads(
            (args.out / "preflight" / "result.json").read_text()
        )
        if (
            int(preflight["exit_code"]) != 0
            or int(preflight["secant_path_counter"]) <= 0
            or int(preflight["rss_anon_peak_kb"]) <= 0
        ):
            parser.error("saved preflight did not pass")
        existing = read_journal(journal)
    else:
        preflight_dir = args.out / "preflight"
        preflight_dir.mkdir()
        raw = json.loads(argv_path(archive, CELLS[0]).read_text())
        preflight_arm = Arm("mean", "bofill")
        preflight_command = [
            "setarch",
            "-R",
            "taskset",
            "-c",
            "0",
            str(binaries["B"]),
            *rewrite(raw, archive, preflight_dir, 0, preflight_arm),
        ]
        (preflight_dir / "command.json").write_text(
            json.dumps(preflight_command, indent=2)
        )
        code, wall, ru_maxrss = run_process(
            preflight_command,
            preflight_dir,
            envs["B"],
            preflight_dir / "stdout.log",
            preflight_dir / "stderr.log",
        )
        preflight_stdout = (
            preflight_dir / "stdout.log"
        ).read_text(errors="replace")
        preflight_stderr = (
            preflight_dir / "stderr.log"
        ).read_text(errors="replace")
        preflight_parsed = parse_log(preflight_stdout, code)
        rss_anon = int(
            last(
                preflight_stderr,
                r"^Benchmark RssAnon peak kB:\s*(\d+)",
                "0",
            )
        )
        vmhwm = int(
            last(
                preflight_stderr,
                r"^Benchmark VmHWM peak kB:\s*(\d+)",
                "0",
            )
        )
        path_counter = sum(
            int(preflight_parsed[field]) for field in COUNTERS
        )
        preflight = {
            "exit_code": code,
            "wall_s": wall,
            "rss_anon_peak_kb": rss_anon,
            "ru_maxrss_kb": ru_maxrss,
            "vmhwm_peak_kb": vmhwm,
            "secant_path_counter": path_counter,
            "stdout_sha256": sha256(preflight_dir / "stdout.log"),
            "stderr_sha256": sha256(preflight_dir / "stderr.log"),
        }
        (preflight_dir / "result.json").write_text(
            json.dumps(preflight, indent=2) + "\n"
        )
        if code != 0 or path_counter <= 0 or rss_anon <= 0:
            print("preflight failed its process checks", file=sys.stderr)
            return 2
        descriptor = os.open(
            journal,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o644,
        )
        os.fsync(descriptor)
        os.close(descriptor)
        existing = []
    run_order = 0
    block_order = 0
    for seed in range(6):
        ordered_arms = arms()
        shift = seed % len(ordered_arms)
        ordered_arms = ordered_arms[shift:] + ordered_arms[:shift]
        for cell in CELLS:
            raw = json.loads(argv_path(archive, cell).read_text())
            for comparison_arm in ordered_arms:
                block_order += 1
                plan = (
                    ("A", "A", Arm("off", "none")),
                    ("B1", "B", comparison_arm),
                    ("B2", "B", comparison_arm),
                    ("A2", "A2", Arm("off", "none")),
                )
                for position, build, executed_arm in plan:
                    run_order += 1
                    planned_id = run_identifier(
                        run_order,
                        cell,
                        seed,
                        comparison_arm,
                        position,
                    )
                    if run_order <= len(existing):
                        saved = existing[run_order - 1]
                        expected = {
                            "run_order": str(run_order),
                            "block_order": str(block_order),
                            "block_position": position,
                            "run_id": planned_id,
                            "system": cell,
                            "seed": str(seed),
                            "build": build,
                            "comparison_arm": comparison_arm.name,
                            "method": comparison_arm.method,
                            "executed_arm": executed_arm.name,
                        }
                        for field, value in expected.items():
                            if saved[field] != value:
                                parser.error(
                                    f"saved row {run_order} differs at {field}"
                                )
                        continue
                    row = execute(
                        run_order=run_order,
                        block_order=block_order,
                        block_position=position,
                        cell=cell,
                        seed=seed,
                        build=build,
                        binary=binaries[build],
                        revision=revisions[build],
                        comparison_arm=comparison_arm,
                        executed_arm=executed_arm,
                        raw=raw,
                        archive=archive,
                        root=args.out,
                        env=envs[build],
                        machine=host_identifier(),
                    )
                    append_journal(journal, row)
                    print(
                        f"{run_order:05d} block={block_order:04d} "
                        f"{cell} seed={seed} {comparison_arm.label} "
                        f"{position} {row['stop_reason']} "
                        f"calls={row['true_force_calls']}",
                        flush=True,
                    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
