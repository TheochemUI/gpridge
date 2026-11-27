#!/usr/bin/env python3
"""Verify the rank/grid/thread matrix is bit-identical across SIMD builds."""

from __future__ import annotations

import argparse
import filecmp
import subprocess
import sys
import tempfile
from pathlib import Path


def parse_baseline(value: str) -> tuple[str, Path]:
    label, separator, executable = value.partition("=")
    if not separator or not label or not executable:
        raise argparse.ArgumentTypeError("expected LABEL=/path/to/test-binary")
    return label, Path(executable).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpiexec", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument(
        "--baseline",
        action="append",
        type=parse_baseline,
        required=True,
        help="SIMD baseline and deterministic test binary as LABEL=PATH",
    )
    args = parser.parse_args()
    if len(args.baseline) < 2:
        parser.error("at least two --baseline builds are required")

    labels = [label for label, _ in args.baseline]
    if len(set(labels)) != len(labels):
        parser.error("baseline labels must be unique")
    for label, executable in args.baseline:
        if not executable.is_file():
            parser.error(f"{label} test binary does not exist: {executable}")

    matrix_script = Path(__file__).with_name(
        "test_band_cmp_ranks_grids_threads.py"
    )
    with tempfile.TemporaryDirectory(prefix="gpr_simd_baseline_cmp_") as tmp:
        root = Path(tmp)
        for label, executable in args.baseline:
            dump_dir = root / label
            command = [
                sys.executable,
                str(matrix_script),
                "--mpiexec",
                args.mpiexec,
                "--test-bin",
                str(executable),
                "--workdir",
                args.workdir,
                "--dump-dir",
                str(dump_dir),
            ]
            completed = subprocess.run(command, check=False)
            if completed.returncode != 0:
                return completed.returncode

        reference_label = labels[0]
        reference_dir = root / reference_label
        reference_files = sorted(
            path.relative_to(reference_dir)
            for path in reference_dir.iterdir()
            if path.is_file()
        )
        if not reference_files:
            sys.stderr.write(f"no matrix payloads from {reference_label}\n")
            return 1

        for label in labels[1:]:
            candidate_dir = root / label
            candidate_files = sorted(
                path.relative_to(candidate_dir)
                for path in candidate_dir.iterdir()
                if path.is_file()
            )
            if candidate_files != reference_files:
                sys.stderr.write(
                    f"payload set differs: {label} != {reference_label}\n"
                )
                return 1
            for relative_path in reference_files:
                reference = reference_dir / relative_path
                candidate = candidate_dir / relative_path
                if not filecmp.cmp(reference, candidate, shallow=False):
                    sys.stderr.write(
                        f"SIMD-baseline mismatch for {relative_path}: "
                        f"{label} != {reference_label}\n"
                    )
                    return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
