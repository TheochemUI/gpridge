#!/usr/bin/env python3
"""Run native performance measurements through the pinned reproducer."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time


def revision(path: Path) -> dict:
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(path), *args], text=True
        ).strip()

    return {
        "path": str(path),
        "commit": git("rev-parse", "HEAD"),
        "tracked_changes": git("status", "--porcelain", "--untracked-files=no"),
    }


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repro", required=True, type=Path)
    parser.add_argument(
        "--source-archive",
        type=Path,
        help="git source archive when running from an exported tree",
    )
    parser.add_argument(
        "--record",
        required=True,
        type=Path,
        help="new JSON record outside the runner's output directory",
    )
    parser.add_argument("--profile", choices=("none", "talp", "nsys"), default="none")
    parser.add_argument("--talp-library", type=Path)
    parser.add_argument("--nsys", default="nsys")
    parser.add_argument("mode", choices=("campaign", "fit"))
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    repro = args.repro.resolve(strict=True)
    owner = Path(__file__).resolve().parents[2]
    script = (
        repro
        / "scripts"
        / (
            "launch_native_campaign.py"
            if args.mode == "campaign"
            else "replay_native_fit.py"
        )
    )
    runner_args = args.runner_args
    if runner_args[:1] == ["--"]:
        runner_args = runner_args[1:]
    if args.mode == "campaign":
        if "--repro" in runner_args:
            parser.error("--repro belongs before campaign")
        runner_args = ["--repro", str(repro), *runner_args]
    environment = dict(os.environ)
    for key in ("GPR_NATIVE_PROFILE", "GPR_TALP_LIBRARY", "GPR_NSYS_EXECUTABLE"):
        environment.pop(key, None)
    profiler = {"mode": args.profile}
    if args.profile == "talp":
        if args.talp_library is None:
            parser.error("talp requires --talp-library")
        library = args.talp_library.resolve(strict=True)
        environment.update(GPR_NATIVE_PROFILE="talp", GPR_TALP_LIBRARY=str(library))
        profiler.update(library=str(library), sha256=checksum(library))
    elif args.profile == "nsys":
        executable = shutil.which(args.nsys)
        if executable is None:
            parser.error("Nsight Systems executable was not found")
        environment.update(GPR_NATIVE_PROFILE="nsys", GPR_NSYS_EXECUTABLE=executable)
        profiler.update(
            executable=executable,
            version=subprocess.check_output(
                [executable, "--version"], text=True
            ).strip(),
        )
    command = [sys.executable, str(script), *runner_args]
    if args.source_archive is None:
        owner_revision = revision(owner)
    else:
        archive = args.source_archive.resolve(strict=True)
        with tarfile.open(archive, "r:gz") as bundle:
            entry = bundle.extractfile("bench/repro/native_performance.py").read()
            if entry != Path(__file__).read_bytes():
                raise ValueError(
                    "performance entry point differs from its source archive"
                )
            owner_revision = {
                "commit": bundle.pax_headers.get("comment"),
                "archive": str(archive),
                "sha256": checksum(archive),
            }
    record = {
        "gpridge": owner_revision,
        "reproducer": revision(repro),
        "entry_sha256": checksum(Path(__file__)),
        "runner_sha256": checksum(script),
        "profiler": profiler,
        "command": command,
    }
    args.record.parent.mkdir(parents=True, exist_ok=True)
    with args.record.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    start = time.monotonic()
    result = subprocess.run(command, env=environment, check=False)
    record.update(exit_code=result.returncode, driver_wall_s=time.monotonic() - start)
    args.record.write_text(json.dumps(record, indent=2) + "\n")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
