#!/usr/bin/env python3
"""default_rgsaddle_library opens this build's librgsaddle.

A meson build tree keeps librgsaddle in the build directory. A prefix
install keeps it in libdir, beside libgpridge, while gpridge lives
in site-packages. The bench resolver has to open that file with
LD_LIBRARY_PATH and RGSADDLE_LIBRARY unset. A librgsaddle.so sitting in
the working directory stays closed unless RGSADDLE_LIBRARY names it.

Exit 77 when this build was not configured with with_python.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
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


def find_built_core(build: Path) -> Path:
    py = build / "python"
    ext = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    matches = sorted(py.glob(f"_core*{ext}"))
    if not matches:
        matches = sorted(py.glob("_core*.so"))
    if len(matches) != 1:
        raise SystemExit(f"expected one {py}/_core*{ext}, found {matches}")
    return matches[0]


def install_core_finder(core: Path) -> None:
    """Load gpridge._core from the meson build path.

    The extension's build RUNPATH is $ORIGIN/.. from build/python, which
    is the build root that holds librgsaddle. A copy in another directory
    would resolve $ORIGIN somewhere else.
    """

    class Finder:
        def find_spec(self, fullname, path, target=None):
            if fullname != "gpridge._core":
                return None
            loader = importlib.machinery.ExtensionFileLoader(fullname, str(core))
            return importlib.util.spec_from_file_location(
                fullname, str(core), loader=loader
            )

    sys.meta_path.insert(0, Finder())


def load_baker(source: Path):
    path = source / "bench" / "baselines" / "baker_irc_rg.py"
    spec = importlib.util.spec_from_file_location("baker_irc_rg", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def resolve_child(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(
            "usage: resolve_rgsaddle_library.py --resolve SOURCE EXPECTED [CORE]",
            file=sys.stderr,
        )
        return 2
    source = Path(argv[0]).resolve()
    expected = Path(argv[1]).resolve()
    core = Path(argv[2]).resolve() if len(argv) == 3 else None
    decoy = Path.cwd() / "librgsaddle.so"
    decoy.write_bytes(b"cwd decoy\n")
    if core is not None:
        install_core_finder(core)
        sys.path.insert(0, str(source / "python"))
    module = load_baker(source)
    os.environ["RGSADDLE_LIBRARY"] = str(decoy.resolve())
    override = module.default_rgsaddle_library()
    if override != str(decoy.resolve()):
        print(
            f"RGSADDLE_LIBRARY override returned {override!r}",
            file=sys.stderr,
        )
        return 1
    os.environ.pop("RGSADDLE_LIBRARY", None)
    got = module.default_rgsaddle_library()
    got_path = Path(got)
    if not got_path.is_absolute():
        print(f"resolver returned {got!r}; expected {expected}", file=sys.stderr)
        _explain_import(source)
        return 1
    if got_path.resolve() == decoy.resolve():
        print(f"resolver opened the cwd decoy {decoy}", file=sys.stderr)
        return 1
    if got_path.resolve() != expected:
        print(
            f"resolver returned {got_path.resolve()} ; expected {expected}",
            file=sys.stderr,
        )
        return 1
    import ctypes

    lib = ctypes.CDLL(str(got_path))
    if getattr(lib, "rgsaddle_abi_stamp", None) is None:
        print(f"{got_path} has no rgsaddle_abi_stamp", file=sys.stderr)
        return 1
    print(f"resolved {got_path.resolve()}")
    return 0


def _explain_import(source: Path) -> None:
    sys.path.insert(0, str(source / "python"))
    try:
        import gpridge._core  # noqa: F401
    except Exception as exc:  # noqa: BLE001 - report the loader error
        print(f"import gpridge._core failed: {exc}", file=sys.stderr)
    maps = Path("/proc/self/maps")
    if not maps.is_file():
        return
    for line in maps.read_text(errors="replace").splitlines():
        if "rgsaddle" in line or "gpridge" in line or "gpr_engine" in line:
            print(line, file=sys.stderr)


def spawn(
    source: Path, expected: Path, core: Path | None, pythonpath: str | None
) -> None:
    env = os.environ.copy()
    for name in ("LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT", "RGSADDLE_LIBRARY"):
        env.pop(name, None)
    if pythonpath:
        env["PYTHONPATH"] = pythonpath
    else:
        env.pop("PYTHONPATH", None)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--resolve",
        str(source),
        str(expected),
    ]
    if core is not None:
        cmd.append(str(core))
    with tempfile.TemporaryDirectory(prefix="gpr-rgsaddle-decoy-") as decoy_dir:
        print("+", " ".join(cmd), f"(cwd={decoy_dir})", flush=True)
        subprocess.run(cmd, check=True, env=env, cwd=decoy_dir)


def installed_layout(destdir: Path) -> tuple[Path, Path]:
    ext = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    cores = sorted(
        path for path in destdir.rglob("_core*" + ext) if path.parent.name == "gpridge"
    )
    if len(cores) != 1:
        raise SystemExit(f"expected one installed gpridge/_core, found {cores}")
    saddles: list[Path] = []
    for optim in destdir.rglob("libgpridge.so"):
        sibling = optim.parent / "librgsaddle.so"
        if sibling.is_file():
            saddles.append(sibling)
    if len(saddles) != 1:
        raise SystemExit(
            f"expected one librgsaddle.so beside libgpridge.so, found {saddles}"
        )
    return cores[0].parent.parent, saddles[0]


def parent(argv: list[str]) -> int:
    if len(argv) != 4:
        print(
            "usage: resolve_rgsaddle_library.py MESON SOURCE BUILD",
            file=sys.stderr,
        )
        return 2
    meson, source_s, build_s = argv[1], argv[2], argv[3]
    source = Path(source_s).resolve()
    build = Path(build_s).resolve()
    if not option_is_true(build, "with_python"):
        return skip("with_python is false")
    saddle = build / "librgsaddle.so"
    if not saddle.is_file():
        print(f"missing {saddle}", file=sys.stderr)
        return 1
    core = find_built_core(build)
    print(f"build core {core}")
    spawn(source, saddle, core, None)
    with tempfile.TemporaryDirectory(prefix="gpr-rgsaddle-inst-") as prefix:
        destdir = Path(prefix)
        run([meson, "install", "-C", str(build), "--destdir", str(destdir)])
        platlib, installed = installed_layout(destdir)
        print(f"install platlib {platlib}")
        print(f"install librgsaddle {installed}")
        spawn(source, installed, None, str(platlib))
    return 0


def main(argv: list[str]) -> int:
    if len(argv) >= 2 and argv[1] == "--resolve":
        return resolve_child(argv[2:])
    return parent(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
