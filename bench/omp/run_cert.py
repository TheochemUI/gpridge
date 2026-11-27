#!/usr/bin/env python3
"""Run the certificate and record head, tree, command, and exit."""

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def rev(name):
    return subprocess.check_output(
        ["git", "rev-parse", name], cwd=ROOT, text=True
    ).strip()


def main():
    head = rev("HEAD")
    tree = rev("HEAD^{tree}")
    shown = "python3 bench/omp/run_cert.py " + " ".join(sys.argv[1:])
    print(f"HEAD {head}")
    print(f"TREE {tree}")
    print(f"CMD {shown}")
    cert = subprocess.run(
        [str(ROOT / "build-omp/cert")], cwd=ROOT, text=True, capture_output=True
    )
    sys.stdout.write(cert.stdout)
    if cert.stderr.strip():
        print("CERT_STDERR_BEGIN")
        sys.stdout.write(
            cert.stderr if cert.stderr.endswith("\n") else cert.stderr + "\n"
        )
        print("CERT_STDERR_END")
    print(f"CERT_EXIT {cert.returncode}")
    if len(sys.argv) > 1:
        with tempfile.NamedTemporaryFile("w", delete=False) as handle:
            handle.write(cert.stdout)
            cert_path = handle.name
        check = subprocess.run(
            [
                sys.executable,
                str(ROOT / "bench/omp/check_mpmath.py"),
                cert_path,
                sys.argv[1],
            ],
            cwd=ROOT,
            text=True,
            capture_output=True,
        )
        print("MPMATH_BEGIN")
        sys.stdout.write(
            check.stdout if check.stdout.endswith("\n") else check.stdout + "\n"
        )
        print("MPMATH_END")
        print(f"MPMATH_EXIT {check.returncode}")
        return 0 if cert.returncode == 0 and check.returncode == 0 else 1
    return cert.returncode


if __name__ == "__main__":
    raise SystemExit(main())
