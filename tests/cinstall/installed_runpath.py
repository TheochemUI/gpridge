#!/usr/bin/env python3
"""Installed drivers must not keep the build directory on DT_RUNPATH.

``meson install --destdir`` with ``-Dlibdir=lib/x86_64-linux-gnu`` puts
``libreadcon_core.so``, ``libgpridge.so`` and ``librgsaddle.so`` in that
libdir. ``$ORIGIN/../lib`` does not name it. The installed ``gprn`` and
``gprd`` have to find the libdir through ``$ORIGIN`` relative to bindir,
``readelf -d`` must not report the build directory, and ``gprn --help``
must run with ``LD_LIBRARY_PATH`` unset.

Exit 77 when ``readelf`` or ``patchelf`` is missing.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

MULTIARCH_LIBDIR = "lib/x86_64-linux-gnu"
CHECKED = ("gprn", "gprd", "libgpridge.so")
NEEDED = ("libreadcon_core.so", "libgpridge.so", "librgsaddle.so")


def skip_missing_tools() -> int | None:
    missing = [name for name in ("readelf", "patchelf") if shutil.which(name) is None]
    if missing:
        print("skip: missing " + ", ".join(missing), file=sys.stderr)
        return 77
    return None


def build_option(build: Path, name: str) -> str:
    path = build / "meson-info" / "intro-buildoptions.json"
    if not path.is_file():
        return ""
    options = json.loads(path.read_text(encoding="utf-8"))
    for item in options:
        if item.get("name") == name:
            return str(item.get("value"))
    return ""


def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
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
    return subprocess.run(cmd, check=True, text=True, env=env, **kwargs)  # type: ignore[arg-type]


def multiarch_build_dir(source: Path) -> Path:
    """Return a per-user, per-source build directory under the temp root."""
    uid = getattr(os, "getuid", lambda: 0)()
    digest = hashlib.sha256(str(source.resolve()).encode("utf-8")).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / f"gpridge-installed-runpath-{uid}-{digest}"


def can_reconfigure(dest: Path, source: Path) -> bool:
    """Return True only when dest is a clean Meson build for this exact source."""
    info_path = dest / "meson-info" / "meson-info.json"
    if not info_path.is_file():
        return False
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(info, dict) or info.get("error"):
        return False
    directories = info.get("directories")
    if not isinstance(directories, dict):
        return False
    configured_source = directories.get("source")
    if not isinstance(configured_source, str) or not configured_source:
        return False
    try:
        return Path(configured_source).resolve() == source.resolve()
    except OSError:
        return False


def ensure_multiarch_build(meson: str, source: Path, hinted: Path | None) -> Path:
    """Reuse a build already configured with the multiarch libdir."""
    if hinted is not None and build_option(hinted, "libdir") == MULTIARCH_LIBDIR:
        return hinted
    dest = multiarch_build_dir(source)
    cmd = [
        meson,
        "setup",
        str(dest),
        str(source),
        f"-Dlibdir={MULTIARCH_LIBDIR}",
        "-Dwith_tests=false",
        "-Duse_hdf5=false",
    ]
    if hinted is not None:
        use_openblas = build_option(hinted, "use_openblas").lower()
        if use_openblas in ("true", "false"):
            cmd.append(f"-Duse_openblas={use_openblas}")
    if can_reconfigure(dest, source):
        cmd.insert(2, "--reconfigure")
    elif dest.is_symlink() or dest.is_file():
        dest.unlink()
    elif dest.exists():
        shutil.rmtree(dest)
    run(cmd)
    return dest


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


def contains_build_dir(entry: str, build: Path) -> bool:
    build_text = str(build)
    resolved = str(build.resolve())
    return build_text in entry or resolved in entry


def ldd_map(binary: Path) -> dict[str, str]:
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
    found: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=>" not in line:
            continue
        name, rest = line.split("=>", 1)
        name = name.strip()
        rest = rest.strip()
        if rest.startswith("not found"):
            found[name] = ""
            continue
        path = rest.split()[0]
        if path.startswith("/"):
            found[name] = path
    return found


def main(argv: list[str]) -> int:
    skipped = skip_missing_tools()
    if skipped is not None:
        return skipped
    if len(argv) not in (3, 4):
        print(
            "usage: installed_runpath.py MESON SOURCE [BUILD]",
            file=sys.stderr,
        )
        return 2
    meson = argv[1]
    source = Path(argv[2]).resolve()
    hinted = Path(argv[3]).resolve() if len(argv) == 4 else None
    build = ensure_multiarch_build(meson, source, hinted)
    prefix = build_option(build, "prefix") or "/usr/local"
    bindir = build_option(build, "bindir") or "bin"
    libdir = build_option(build, "libdir")
    if libdir != MULTIARCH_LIBDIR:
        print(
            f"{build}: libdir is {libdir!r}, want {MULTIARCH_LIBDIR}", file=sys.stderr
        )
        return 1
    with tempfile.TemporaryDirectory(prefix="gpr-inst-") as tmpdir:
        destdir = Path(tmpdir)
        run([meson, "install", "-C", str(build), "--destdir", str(destdir)])
        staged = destdir / prefix.lstrip("/")
        locations = {
            "gprn": staged / bindir / "gprn",
            "gprd": staged / bindir / "gprd",
            "libgpridge.so": staged / libdir / "libgpridge.so",
        }
        failed = False
        for name in CHECKED:
            binary = locations[name]
            if not binary.is_file():
                print(f"missing installed file {binary}", file=sys.stderr)
                failed = True
                continue
            entries = runpath_entries(binary)
            print(f"{name} RUNPATH: {':'.join(entries)}")
            for entry in entries:
                if contains_build_dir(entry, build):
                    print(
                        f"{name}: RUNPATH entry {entry} contains the build directory {build}",
                        file=sys.stderr,
                    )
                    failed = True
        gprn = locations["gprn"]
        if gprn.is_file():
            env = os.environ.copy()
            env.pop("LD_LIBRARY_PATH", None)
            env.pop("LD_PRELOAD", None)
            proc = subprocess.run(
                [str(gprn), "--help"],
                check=False,
                capture_output=True,
                text=True,
                env=env,
            )
            print(f"gprn --help exit {proc.returncode}")
            if proc.returncode != 0:
                sys.stderr.write(proc.stderr)
                failed = True
            loaded = ldd_map(gprn)
            stage_root = str(destdir.resolve())
            build_root = str(build.resolve())
            for soname in NEEDED:
                path = loaded.get(soname)
                if path is None:
                    print(
                        f"gprn: {soname} is not a dynamic dependency", file=sys.stderr
                    )
                    failed = True
                    continue
                if not path:
                    print(f"gprn: {soname} => not found", file=sys.stderr)
                    failed = True
                    continue
                print(f"gprn: {soname} => {path}")
                if path.startswith(build_root + os.sep) or path == build_root:
                    print(f"gprn: {soname} loaded from the build tree", file=sys.stderr)
                    failed = True
                elif not path.startswith(stage_root + os.sep):
                    print(
                        f"gprn: {soname} resolved outside the destdir", file=sys.stderr
                    )
                    failed = True
        return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
