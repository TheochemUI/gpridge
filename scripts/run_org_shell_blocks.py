#!/usr/bin/env python3
"""Run the shell blocks of an org tutorial, in order, as one script.

Blocks written ``#+begin_src bash`` or ``#+begin_src sh`` run in a fresh
working directory under bash with ``set -euo pipefail``; a failing command
fails the run. A block whose header carries ``:eval no`` is skipped (it
shows output or an optional step). A block whose header carries
``:requires mod1,mod2`` runs only when those Python modules import.

``gprn`` in the blocks resolves to the binary given with --gprn, so a test
can run the tutorial against the build tree without installing it.
``--gprd`` does the same for the dimer driver. A block header
``:needs-env NAME`` is skipped unless that variable is set and non-empty.

    python scripts/run_org_shell_blocks.py docs/orgmode/tutorials/X.org \\
        --gprn builddir/gprn [--gprd builddir/gprd] [--workdir DIR] [--keep]
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCK = re.compile(
    r"^[ \t]*#\+begin_src[ \t]+(?:bash|sh)\b([^\n]*)\n(.*?)^[ \t]*#\+end_src",
    re.S | re.M | re.I,
)


def runnable_blocks(text: str) -> list[str]:
    out = []
    for header, body in BLOCK.findall(text):
        if re.search(r":eval\s+no\b", header):
            continue
        need = re.search(r":requires\s+(\S+)", header)
        if need:
            mods = need.group(1).split(",")
            if any(importlib.util.find_spec(m) is None for m in mods):
                print(f"skip block needing {need.group(1)}", file=sys.stderr)
                continue
        env_name = re.search(r":needs-env\s+([A-Za-z_][A-Za-z0-9_]*)", header)
        if env_name and not os.environ.get(env_name.group(1)):
            print(f"skip block needing {env_name.group(1)}", file=sys.stderr)
            continue
        out.append(body)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("page", type=Path)
    ap.add_argument("--gprn", type=Path, required=True)
    ap.add_argument("--gprd", type=Path)
    ap.add_argument("--workdir", type=Path)
    ap.add_argument("--keep", action="store_true",
                    help="keep the working directory")
    args = ap.parse_args()

    blocks = runnable_blocks(args.page.read_text())
    if not blocks:
        print(f"{args.page} has no runnable shell block", file=sys.stderr)
        return 1
    gprn = args.gprn.resolve()
    if not os.access(gprn, os.X_OK):
        print(f"{gprn} is not executable", file=sys.stderr)
        return 1

    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="org-tutorial-"))
    workdir.mkdir(parents=True, exist_ok=True)
    bindir = workdir / ".bin"
    bindir.mkdir(exist_ok=True)
    link = bindir / "gprn"
    if link.exists() or link.is_symlink():
        link.unlink()
    link.symlink_to(gprn)
    if args.gprd is not None:
        gprd = args.gprd.resolve()
        if not os.access(gprd, os.X_OK):
            print(f"{gprd} is not executable", file=sys.stderr)
            return 1
        dimer = bindir / "gprd"
        if dimer.exists() or dimer.is_symlink():
            dimer.unlink()
        dimer.symlink_to(gprd)

    env = dict(os.environ)
    env["PATH"] = f"{bindir}{os.pathsep}{env.get('PATH', '')}"
    env["GPRIDGE_ROOT"] = str(ROOT)
    script = "set -euo pipefail\n" + "\n".join(blocks)
    print(f"running {len(blocks)} blocks of {args.page} in {workdir}")
    result = subprocess.run(["bash", "-c", script], cwd=workdir, env=env)
    if result.returncode == 0 and not (args.keep or args.workdir):
        shutil.rmtree(workdir, ignore_errors=True)
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
