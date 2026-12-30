#!/usr/bin/env python3
"""Run a cargo test command and fail unless exactly the named test passed.

cargo exits 0 when a filter matches no test, and an ``#[ignore]`` test that
is filtered without ``--ignored`` is reported as ignored, not run. Either
would pass a test that never ran, so the libtest report must show one test
run, the named test ok, and one passed.

GPR_SANITIZER_PRELOAD and GPR_TEST_LIBRARY_PATH go in front of LD_PRELOAD and
LD_LIBRARY_PATH for the test executable only, not for cargo and the compilers.
"""

from __future__ import annotations

import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

RUNNING = re.compile(r"^running (\d+) tests?$")
RESULT = re.compile(r"^test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored;")


def host_target_triple(cargo: str) -> str:
    rustc = Path(cargo).with_name("rustc")
    cmd = [str(rustc) if rustc.is_file() else "rustc", "-vV"]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("host:"):
            return line.split(":", 1)[1].strip()
    raise RuntimeError("rustc -vV did not report a host triple")


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: run_one_cargo_test.py TEST CARGO [ARGS...]", file=sys.stderr)
        return 2
    name = sys.argv[1]
    env = dict(os.environ)
    preload = env.get("GPR_SANITIZER_PRELOAD", "").strip()
    library_path = env.get("GPR_TEST_LIBRARY_PATH", "").strip()
    with tempfile.TemporaryDirectory() as tmpdir:
        exports = []
        for variable, value in (
            ("LD_PRELOAD", preload),
            ("LD_LIBRARY_PATH", library_path),
        ):
            if value:
                existing = env.get(variable, "").strip()
                combined = f"{value}{os.pathsep}{existing}" if existing else value
                exports.append(f"export {variable}={shlex.quote(combined)}\n")
        if exports:
            triple = host_target_triple(sys.argv[2])
            runner_var = "CARGO_TARGET_" + triple.upper().replace("-", "_") + "_RUNNER"
            runner_path = Path(tmpdir) / "test_runner.sh"
            runner_path.write_text(f'#!/bin/sh\n{"".join(exports)}exec "$@"\n')
            runner_path.chmod(runner_path.stat().st_mode | stat.S_IXUSR)
            env[runner_var] = str(runner_path)
        result = subprocess.run(
            sys.argv[2:],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    sys.stdout.write(result.stdout)
    if result.returncode != 0:
        return result.returncode

    lines = [line.strip() for line in result.stdout.splitlines()]
    running = [int(m[1]) for m in map(RUNNING.match, lines) if m]
    results = [m.groups() for m in map(RESULT.match, lines) if m]
    problems = []
    if running != [1]:
        problems.append(f"expected one 'running 1 test' line, got {running}")
    if results != [("ok", "1", "0", "0")]:
        problems.append(f"expected one result of 1 passed, got {results}")
    if f"test {name} ... ok" not in lines:
        problems.append(f"no 'test {name} ... ok' line")
    for problem in problems:
        print(f"{name}: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
