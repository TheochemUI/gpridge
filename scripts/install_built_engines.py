#!/usr/bin/env python3
"""Install engine libraries only when this build produced them.

``meson install --no-rebuild`` errors if an install target's output is
missing. Optional engines (``use_lammps=auto`` with no ``liblammps_engine.so``,
and every driver under ``engines/<name>/``) are therefore not install
targets. This script copies a file only when it is already in the build tree.

The torch engines (``libuma_engine.so``, ``libmetatomic_engine.so``) are
built in rgpot's ``CppCore`` tree, which a subproject does not install, and
the drivers load them by name from the library directory, so they are
installed here too.

A copy is not relinked, so it keeps the run path of the build. Entries in the
build or source tree go when the build directory does, and the loader would
search them first, so they are dropped from the copy, the library directory
is put first (``$ORIGIN`` for a library) to find the libraries installed
beside it, and the result is written as an RPATH, which also applies to the
copy's own dependencies.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

TORCH_ENGINES = (
    os.path.join(
        "subprojects", "rgpot", "CppCore", "rgpot", "UmaPot", "libuma_engine.so"
    ),
    os.path.join(
        "subprojects",
        "rgpot",
        "CppCore",
        "rgpot",
        "MetatomicPot",
        "libmetatomic_engine.so",
    ),
)


def destination(prefix: str, path: str) -> str:
    if os.path.isabs(path):
        destdir = os.environ.get("DESTDIR", "")
        return os.path.join(destdir, path.lstrip(os.sep)) if destdir else path
    return os.path.join(prefix, path)


def installed_run_path(
    current: str, trees: tuple[str, ...], origin: str = "$ORIGIN"
) -> str:
    """``origin``, then the absolute entries of ``current`` outside ``trees``."""
    kept = [origin]
    for entry in current.split(":"):
        if not entry or entry in kept or not os.path.isabs(entry):
            continue
        real = os.path.realpath(entry)
        if any(real == tree or real.startswith(tree + os.sep) for tree in trees):
            continue
        kept.append(entry)
    return ":".join(kept)


def relocate(path: str, trees: tuple[str, ...], origin: str) -> None:
    patchelf = shutil.which("patchelf")
    if patchelf is None:
        print(
            f"install_built_engines: no patchelf; {path} keeps the build's run path",
            file=sys.stderr,
        )
        return
    current = subprocess.run(
        [patchelf, "--print-rpath", path], check=True, capture_output=True, text=True
    ).stdout.strip()
    subprocess.run(
        [
            patchelf,
            "--force-rpath",
            "--set-rpath",
            installed_run_path(current, trees, origin),
            path,
        ],
        check=True,
    )


def copy_if_present(
    src: str, destdir: str, trees: tuple[str, ...] = (), origin: str = "$ORIGIN"
) -> None:
    if not os.path.isfile(src):
        return
    if os.environ.get("MESON_INSTALL_DRY_RUN"):
        return
    os.makedirs(destdir, exist_ok=True)
    target = os.path.join(destdir, os.path.basename(src))
    shutil.copy2(src, target)
    os.chmod(target, os.stat(target).st_mode | 0o200)
    if trees:
        relocate(target, trees, origin)


def capnp_rpc_dir(binary: str) -> str:
    """Directory of libcapnp-rpc resolved for the build-tree ``binary``."""
    ldd = shutil.which("ldd")
    if ldd is None:
        return ""
    proc = subprocess.run([ldd, binary], check=False, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if "libcapnp-rpc" not in line or "=>" not in line:
            continue
        rest = line.split("=>", 1)[1].strip()
        if rest.startswith("not found"):
            return ""
        path = rest.split()[0]
        if path.startswith("/"):
            return os.path.dirname(os.path.realpath(path))
    return ""


def anchor_rgpot_capnp(libdir: str, build: str) -> None:
    """Record the Cap'n Proto rpc directory on the installed librgpot.

    Meson installs that subproject library with ``$ORIGIN`` alone. libcapnp-rpc
    lives in the toolchain libdir, and an RPATH on librgpot is what the loader
    searches for that dependency.
    """
    if os.environ.get("MESON_INSTALL_DRY_RUN"):
        return
    built = os.path.join(build, "subprojects", "rgpot", "CppCore", "librgpot.so")
    patchelf = shutil.which("patchelf")
    if patchelf is None or not os.path.isfile(built) or not os.path.isdir(libdir):
        return
    capnp_dir = capnp_rpc_dir(built)
    if not capnp_dir:
        return
    seen: set[str] = set()
    for name in os.listdir(libdir):
        if not name.startswith("librgpot.so"):
            continue
        path = os.path.realpath(os.path.join(libdir, name))
        if path in seen or not os.path.isfile(path):
            continue
        seen.add(path)
        current = subprocess.run(
            [patchelf, "--print-rpath", path],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        entries = [entry for entry in current.split(":") if entry]
        if "$ORIGIN" not in entries:
            entries.insert(0, "$ORIGIN")
        if capnp_dir in entries:
            continue
        # The toolchain prefix can sit inside the source tree (.pixi). It
        # outlives the build directory, so it stays on the installed RPATH.
        entries.append(capnp_dir)
        os.chmod(path, os.stat(path).st_mode | 0o200)
        subprocess.run(
            [patchelf, "--force-rpath", "--set-rpath", ":".join(entries), path],
            check=True,
        )


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: install_built_engines.py LIBDIR BINDIR", file=sys.stderr)
        return 2
    prefix = os.environ["MESON_INSTALL_DESTDIR_PREFIX"]
    build = os.environ["MESON_BUILD_ROOT"]
    trees = tuple(
        os.path.realpath(os.environ[name])
        for name in ("MESON_BUILD_ROOT", "MESON_SOURCE_ROOT")
        if os.environ.get(name)
    )
    libdir = destination(prefix, sys.argv[1])
    bindir = destination(prefix, sys.argv[2])
    for name in ("liblammps_engine.so", "libcpmd_engine.so", "libcp2k_engine.so"):
        copy_if_present(os.path.join(build, name), libdir, trees)
    for relative in TORCH_ENGINES:
        copy_if_present(os.path.join(build, relative), libdir, trees)
    # Stripped libira.so and libscalapack.so already carry their clean
    # $ORIGIN:<env_libdir> RPATH from strip_openblas_needed.py (including when
    # .pixi sits inside MESON_SOURCE_ROOT), so install them verbatim over any
    # unstripped subproject copy without stripping source-tree env paths.
    for stripped in (
        os.path.join(build, "libira.so"),
        os.path.join(build, "subprojects", "ira_stripped", "libira.so"),
        os.path.join(build, "subprojects", "scalapack_stripped", "libscalapack.so"),
    ):
        copy_if_present(stripped, libdir)
    anchor_rgpot_capnp(libdir, build)
    engines = os.path.join(build, "subprojects", "rgpot", "engines")
    if os.path.isdir(engines):
        # The program finds the libraries in the library directory.
        lib_from_bin = os.path.join("$ORIGIN", os.path.relpath(libdir, bindir))
        copy_if_present(os.path.join(engines, "rgpot-lj"), bindir, trees, lib_from_bin)
        for dirpath, dirnames, filenames in os.walk(engines):
            dirnames[:] = [name for name in dirnames if not name.endswith(".p")]
            for filename in filenames:
                if filename.endswith(".so"):
                    copy_if_present(os.path.join(dirpath, filename), libdir, trees)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
