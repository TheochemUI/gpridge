#!/usr/bin/env python3
"""Verify byte-identical bands across six grids and two thread controls."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import filecmp
import os
import subprocess
import sys
import tempfile
from pathlib import Path


CELLS = ("16_oxirane", "19_hnccs", "11_grignard")
GRIDS_BY_RANKS = {
    ranks: tuple(rows for rows in range(1, ranks + 1) if ranks % rows == 0)
    for ranks in (1, 2, 4)
}
THREADS = (1, 2, 4, 8)
OMP_THREADS = (1, 2, 4, 8)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mpiexec", required=True)
    parser.add_argument("--test-bin", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument(
        "--dump-dir",
        type=Path,
        help="keep matrix payloads in this directory for cross-build comparison",
    )
    args = parser.parse_args()

    dump_context = (
        nullcontext(args.dump_dir)
        if args.dump_dir is not None
        else tempfile.TemporaryDirectory(prefix="gpr_band_cmp_")
    )
    with dump_context as tmp:
        dump_dir = Path(tmp)
        dump_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["GPR_DUMP_BAND_CON_DIR"] = str(dump_dir)

        for omp_threads in OMP_THREADS:
            env["OMP_NUM_THREADS"] = str(omp_threads)
            for np in (*GRIDS_BY_RANKS, 8):
                filters = [
                    "DeterministicRanksThreadsTest.LocalBandSharesTheOracleAcrossRanks"
                ]
                if np in GRIDS_BY_RANKS:
                    filters.append(
                        "DeterministicRanksThreadsTest."
                        "OxiraneHnccsGrignardBandCallsAndHyperparametersBitIdenticalAcrossRanksGridsThreads"
                    )
                cmd = [
                    args.mpiexec,
                    "-np",
                    str(np),
                    "--oversubscribe",
                    args.test_bin,
                    "--gtest_filter=" + ":".join(filters),
                ]
                proc = subprocess.run(
                    cmd,
                    cwd=args.workdir,
                    env=env,
                    capture_output=True,
                    text=True,
                )
                if proc.returncode != 0:
                    sys.stderr.write(proc.stdout)
                    sys.stderr.write(proc.stderr)
                    return proc.returncode

        reference = dump_dir / "local_np1_rank0_t1_o1.txt"
        if not reference.is_file() or not reference.stat().st_size:
            sys.stderr.write(f"missing local band reference: {reference}\n")
            return 1
        for np in (*GRIDS_BY_RANKS, 8):
            for rank in range(np):
                for threads in THREADS:
                    for omp in OMP_THREADS:
                        path = (
                            dump_dir
                            / f"local_np{np}_rank{rank}_t{threads}_o{omp}.txt"
                        )
                        if not path.is_file() or not filecmp.cmp(
                            reference, path, shallow=False
                        ):
                            sys.stderr.write(
                                f"local band mismatch or missing file: {path}\n"
                            )
                            return 1

        for cell in CELLS:
            ref = dump_dir / f"{cell}_np1_r1_t1_o1.con"
            if not ref.is_file() or ref.stat().st_size == 0:
                sys.stderr.write(f"missing reference band file: {ref}\n")
                return 1
            ref_calls = Path(f"{ref}.calls")
            if not ref_calls.is_file() or ref_calls.stat().st_size == 0:
                sys.stderr.write(f"missing reference call count: {ref_calls}\n")
                return 1
            ref_posterior = Path(f"{ref}.posterior")
            if not ref_posterior.is_file() or ref_posterior.stat().st_size == 0:
                sys.stderr.write(f"missing reference posterior: {ref_posterior}\n")
                return 1
            for np, grid_rows in GRIDS_BY_RANKS.items():
                for nprow in grid_rows:
                    for thr in THREADS:
                        for omp_threads in OMP_THREADS:
                            cand = (
                                dump_dir
                                / f"{cell}_np{np}_r{nprow}_t{thr}_o{omp_threads}.con"
                            )
                            if not cand.is_file():
                                sys.stderr.write(
                                    f"missing candidate band file: {cand}\n"
                                )
                                return 1
                            if not filecmp.cmp(ref, cand, shallow=False):
                                sys.stderr.write(
                                    f"cmp mismatch for {cell}: {cand.name} != {ref.name}\n"
                                )
                                return 1
                            cand_calls = Path(f"{cand}.calls")
                            if not cand_calls.is_file():
                                sys.stderr.write(
                                    f"missing candidate call count: {cand_calls}\n"
                                )
                                return 1
                            if not filecmp.cmp(ref_calls, cand_calls, shallow=False):
                                sys.stderr.write(
                                    f"call-count mismatch for {cell}: "
                                    f"{cand_calls.name} != {ref_calls.name}\n"
                                )
                                return 1
                            cand_posterior = Path(f"{cand}.posterior")
                            if not cand_posterior.is_file():
                                sys.stderr.write(
                                    f"missing candidate posterior: {cand_posterior}\n"
                                )
                                return 1
                            if not filecmp.cmp(
                                ref_posterior, cand_posterior, shallow=False
                            ):
                                sys.stderr.write(
                                    f"posterior mismatch for {cell}: "
                                    f"{cand_posterior.name} != "
                                    f"{ref_posterior.name}\n"
                                )
                                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
