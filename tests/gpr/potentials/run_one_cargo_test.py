#!/usr/bin/env python3
"""Run a cargo test command and fail unless exactly the named test passed.

cargo exits 0 when a filter matches no test, and an ``#[ignore]`` test that
is filtered without ``--ignored`` is reported as ignored, not run. Either
would pass a test that never ran, so the libtest report must show one test
run, the named test ok, and one passed.
"""

from __future__ import annotations

import re
import subprocess
import sys

RUNNING = re.compile(r"^running (\d+) tests?$")
RESULT = re.compile(r"^test result: (\w+)\. (\d+) passed; (\d+) failed; (\d+) ignored;")


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: run_one_cargo_test.py TEST CARGO [ARGS...]", file=sys.stderr)
        return 2
    name = sys.argv[1]
    result = subprocess.run(
        sys.argv[2:],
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
