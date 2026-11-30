#!/usr/bin/env python3
"""Run a Python command against the Meson-built _core extension or installed package."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MESON_SKIP_EXIT_CODE = 77


def _find_built_core(build_dir: Path) -> Path | None:
    py_build = build_dir / "python"
    if not py_build.is_dir():
        return None
    for pattern in ("_core*.so", "_core*.pyd", "_core*.dylib"):
        matches = sorted(py_build.glob(pattern))
        if matches:
            return matches[0]
    return None


def _prepend_env_path(env: dict[str, str], key: str, paths: list[Path]) -> None:
    entries = [str(p) for p in paths if p.exists()]
    if not entries:
        return
    existing = env.get(key, "")
    env[key] = (
        os.pathsep.join(entries + [existing]) if existing else os.pathsep.join(entries)
    )


def _installed_core_importable(env: dict[str, str]) -> bool:
    probe = subprocess.run(
        [sys.executable, "-c", "import gpr_optim._core"],
        check=False,
        env=env,
        capture_output=True,
        text=True,
    )
    return probe.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument(
        "--require-extension",
        action="store_true",
        help="Fail instead of returning Meson skip code 77 if _core is unavailable.",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("run_python_with_build_package.py: missing command", file=sys.stderr)
        return 2

    cmd = [sys.executable if token == "@PYTHON@" else token for token in cmd]

    build_dir = args.build_dir.resolve()
    source_dir = args.source_dir.resolve()
    env = dict(os.environ)

    lib_dirs = [
        build_dir,
        build_dir / "subprojects" / "rgpot" / "CppCore",
    ]
    subprojects_dir = build_dir / "subprojects"
    if subprojects_dir.is_dir():
        lib_dirs.extend(sorted(subprojects_dir.glob("readcon-core-*")))
        lib_dirs.extend(sorted(subprojects_dir.glob("readcon-db-*")))
    _prepend_env_path(env, "LD_LIBRARY_PATH", lib_dirs)

    built_core = _find_built_core(build_dir)
    if built_core is not None:
        src_pkg = source_dir / "python" / "gpr_optim"
        with tempfile.TemporaryDirectory(prefix="gpr_py_stage_") as stage_root:
            stage_pkg = Path(stage_root) / "gpr_optim"
            stage_pkg.mkdir(parents=True, exist_ok=True)
            for item in src_pkg.iterdir():
                if item.name == "__pycache__":
                    continue
                if item.name == "__init__.py":
                    # Copy __init__.py rather than symlinking so root conftest.py
                    # does not mistake this staged build tree for the source tree
                    # when an older wheel is also installed in site-packages.
                    shutil.copy2(item, stage_pkg / item.name)
                else:
                    (stage_pkg / item.name).symlink_to(item)
            (stage_pkg / built_core.name).symlink_to(built_core)
            _prepend_env_path(env, "PYTHONPATH", [Path(stage_root)])
            completed = subprocess.run(cmd, check=False, env=env)
            return completed.returncode

    if _installed_core_importable(env):
        completed = subprocess.run(cmd, check=False, env=env)
        return completed.returncode

    msg = (
        "gpr_optim._core is neither built in "
        f"{build_dir / 'python'} nor importable in {sys.executable}"
    )
    if args.require_extension:
        print(f"ERROR: {msg}", file=sys.stderr)
        return 1
    print(f"SKIP: {msg}", file=sys.stderr)
    return MESON_SKIP_EXIT_CODE


if __name__ == "__main__":
    raise SystemExit(main())
