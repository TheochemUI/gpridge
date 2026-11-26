#!/usr/bin/env python3
"""Fail when a test outside OWNERS carries CXX in its env.

tests/meson.build sets CXX on a private environment object for each test
that compiles with the project's compiler. Setting it on the object that
other tests share gives every one of them the project's compiler command.
The check reads the tests Meson recorded for this build directory.

usage: check_test_env_isolation.py BUILD_DIR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

OWNER = "test_rgmin_abi_floor"
OWNERS = {OWNER, "test_install_consumer"}


def main() -> int:
    build_dir = Path(sys.argv[1])
    tests = json.loads(
        (build_dir / "meson-info" / "intro-tests.json").read_text(encoding="utf-8")
    )
    names = {test["name"] for test in tests}
    if OWNER not in names:
        print(f"{OWNER} is not a test of this build", file=sys.stderr)
        return 1
    leaked = sorted(
        test["name"]
        for test in tests
        if "CXX" in (test.get("env") or {}) and test["name"] not in OWNERS
    )
    if "CXX" not in next(t for t in tests if t["name"] == OWNER).get("env", {}):
        print(f"{OWNER} does not set CXX", file=sys.stderr)
        return 1
    if leaked:
        print(
            f"{len(leaked)} tests other than {sorted(OWNERS)} carry CXX in their "
            f"environment, first {leaked[:5]}",
            file=sys.stderr,
        )
        return 1
    print(f"CXX is set for the owning tests only, among {len(tests)} tests")
    return 0


if __name__ == "__main__":
    sys.exit(main())
