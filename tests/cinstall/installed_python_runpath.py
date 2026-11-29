#!/usr/bin/env python3
"""The installed Python extension must load libgpr_optim from libdir.

A prefix install (``do_install`` true, so ``gpr_wheel_rpath`` is empty)
puts ``gpr_optim/_core*.so`` in platlib. The project DT_RUNPATH is the
path from bindir to libdir. From platlib that does not reach
``<prefix>/<libdir>``, ``ldd`` reports ``libgpr_optim.so => not found``,
and ``import gpr_optim._core`` raises ImportError.

Exit 77 when ``python3`` or ``readelf`` is missing, or this build was
not configured with ``with_python``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path


def skip(reason: str) -> int:
    print(f"skip: {reason}", file=sys.stderr)
    return 77


def option_is_true(build: Path, name: str) -> bool:
    path = build / "meson-info" / "intro-buildoptions.json"
    if not path.is_file():
        return False
    options = json.loads(path.read_text(encoding="utf-8"))
    for item in options:
        if item.get("name") != name:
            continue
        value = item.get("value")
        if isinstance(value, bool):
            return value
        return str(value).lower() == "true"
    return False


def build_option(build: Path, name: str) -> str:
    path = build / "meson-info" / "intro-buildoptions.json"
    if not path.is_file():
        return ""
    options = json.loads(path.read_text(encoding="utf-8"))
    for item in options:
        if item.get("name") == name:
            return str(item.get("value"))
    return ""


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    env = os.environ.copy()
    for name in (
        "DESTDIR",
        "MESON_BUILD_ROOT",
        "MESON_SOURCE_ROOT",
        "MESON_INSTALL_DESTDIR_PREFIX",
        "MESON_INSTALL_DRY_RUN",
    ):
        env.pop(name, None)
    subprocess.run(cmd, check=True, text=True, env=env)


def runpath_entries(binary: Path) -> list[str]:
    proc = subprocess.run(
        ["readelf", "-d", str(binary)],
        check=True,
        capture_output=True,
        text=True,
    )
    entries: list[str] = []
    for line in proc.stdout.splitlines():
        if "RPATH" not in line and "RUNPATH" not in line:
            continue
        start = line.find("[")
        end = line.rfind("]")
        if start < 0 or end <= start:
            continue
        entries.extend(part for part in line[start + 1 : end].split(":") if part)
    return entries


def ldd_entries(binary: Path) -> list[tuple[str, str]]:
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("LD_PRELOAD", None)
    proc = subprocess.run(
        ["ldd", str(binary)],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    found: list[tuple[str, str]] = []
    for line in proc.stdout.splitlines():
        if "=>" not in line:
            continue
        name, rest = line.split("=>", 1)
        name = name.strip()
        rest = rest.strip()
        if rest.startswith("not found"):
            found.append((name, ""))
            continue
        path = rest.split()[0]
        found.append((name, path if path.startswith("/") else ""))
    return found


def main(argv: list[str]) -> int:
    missing = [name for name in ("python3", "readelf") if shutil.which(name) is None]
    if missing:
        return skip("missing " + ", ".join(missing))
    if len(argv) not in (3, 4):
        print(
            "usage: installed_python_runpath.py MESON SOURCE [BUILD]",
            file=sys.stderr,
        )
        return 2
    meson = argv[1]
    source = Path(argv[2]).resolve()
    if not (source / "meson.build").is_file():
        print(f"{source} is not the project source", file=sys.stderr)
        return 2
    build = Path(argv[3]).resolve() if len(argv) == 4 else None
    if build is None or not option_is_true(build, "with_python"):
        return skip("with_python is false")
    if not (build / "meson-info" / "meson-info.json").is_file():
        return skip(f"{build} is not a configured build")
    prefix = build_option(build, "prefix") or "/usr/local"
    destdir = Path(tempfile.mkdtemp(prefix="gpr-inst-py-"))
    run([meson, "install", "-C", str(build), "--destdir", str(destdir)])
    cores = sorted(
        path for path in destdir.rglob("_core*.so") if path.parent.name == "gpr_optim"
    )
    if len(cores) != 1:
        print(
            f"expected one installed gpr_optim/_core*.so, found {cores}",
            file=sys.stderr,
        )
        return 1
    core = cores[0]
    ext = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    if not core.name.endswith(ext):
        print(
            f"{core.name} does not match this interpreter ({ext})",
            file=sys.stderr,
        )
        return 1
    failed = False
    build_root = str(build.resolve())
    stage_root = str(destdir.resolve())
    entries = runpath_entries(core)
    print(f"_core RUNPATH: {':'.join(entries)}")
    for entry in entries:
        if build_root in entry or str(build) in entry:
            print(
                f"_core: RUNPATH entry {entry} contains the build directory {build}",
                file=sys.stderr,
            )
            failed = True
    loaded = ldd_entries(core)
    optim = [path for name, path in loaded if name == "libgpr_optim.so"]
    saddle = [path for name, path in loaded if name == "librgsaddle.so"]
    if len(optim) != 1 or not optim[0]:
        print(f"_core: libgpr_optim.so did not resolve ({optim})", file=sys.stderr)
        failed = True
    else:
        print(f"_core: libgpr_optim.so => {optim[0]}")
        if optim[0].startswith(build_root + os.sep) or optim[0] == build_root:
            print("_core: libgpr_optim.so loaded from the build tree", file=sys.stderr)
            failed = True
        elif not optim[0].startswith(stage_root + os.sep):
            print(
                "_core: libgpr_optim.so resolved outside the destdir", file=sys.stderr
            )
            failed = True
    if len(saddle) != 1 or not saddle[0]:
        print(
            f"_core: expected exactly one resolved librgsaddle.so, found {saddle}",
            file=sys.stderr,
        )
        failed = True
    else:
        print(f"_core: librgsaddle.so => {saddle[0]}")
        if saddle[0].startswith(build_root + os.sep) or saddle[0] == build_root:
            print("_core: librgsaddle.so loaded from the build tree", file=sys.stderr)
            failed = True
        elif not saddle[0].startswith(stage_root + os.sep):
            print("_core: librgsaddle.so resolved outside the destdir", file=sys.stderr)
            failed = True
    platlib = core.parent.parent
    python = shutil.which("python3")
    assert python is not None
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("LD_PRELOAD", None)
    env["PYTHONPATH"] = str(platlib)
    proc = subprocess.run(
        [python, "-c", "import gpr_optim._core"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    print(f"import gpr_optim._core exit {proc.returncode} (PYTHONPATH={platlib})")
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr)
        failed = True
    print(f"prefix {prefix}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
