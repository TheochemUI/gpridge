#!/usr/bin/env python3
"""Verify 1-, 2-, and 4-rank MPI policy runs produce bit-identical results."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    if len(sys.argv) != 3:
        print(
            f"usage: {sys.argv[0]} <mpiexec> <test_training_policy_mpi>",
            file=sys.stderr,
        )
        return 2

    mpiexec = sys.argv[1]
    exe = sys.argv[2]

    signatures: dict[int, bytes] = {}
    with tempfile.TemporaryDirectory(prefix="gpr_policy_mpi_sig_") as tmpdir:
        for ranks in (1, 2, 4):
            sig_file = Path(tmpdir) / f"sig_np{ranks}.bin"
            env = dict(os.environ)
            env["GPR_POLICY_SIGNATURE_PATH"] = str(sig_file)
            cmd = [
                mpiexec,
                "-np",
                str(ranks),
                "--oversubscribe",
                exe,
                "--gtest_filter=PolicyMpiTest.RankDivergentPolicyMatchesRootAndNeverCallsNonRoot",
            ]
            proc = subprocess.run(
                cmd, check=False, env=env, capture_output=True, text=True
            )
            if proc.returncode != 0:
                sys.stderr.write(
                    f"mpiexec -np {ranks} failed (rc={proc.returncode}):\n"
                    f"{proc.stdout}\n{proc.stderr}\n"
                )
                return proc.returncode
            if not sig_file.is_file():
                sys.stderr.write(f"missing signature output for -np {ranks}\n")
                return 1
            data = sig_file.read_bytes()
            if not data:
                sys.stderr.write(f"empty signature output for -np {ranks}\n")
                return 1
            signatures[ranks] = data
            digest = hashlib.sha256(data).hexdigest()
            print(f"np={ranks}: {len(data)} bytes sha256={digest}")

    ref = signatures[1]
    for ranks in (2, 4):
        if signatures[ranks] != ref:
            sys.stderr.write(
                f"BIT-IDENTITY MISMATCH: np=1 ({hashlib.sha256(ref).hexdigest()}) "
                f"!= np={ranks} ({hashlib.sha256(signatures[ranks]).hexdigest()})\n"
            )
            return 1

    print("OK: 1, 2, and 4 MPI ranks produced bit-identical policy outputs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
