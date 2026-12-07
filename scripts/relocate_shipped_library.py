#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Copy a shared library and retarget a run path that was relative to it.

The rgpot subproject records DT_RUNPATH with $ORIGIN meaning the
directory of librgpot.so.<version> in CppCore. gpridge copies that file
to the build root under the SONAME. $ORIGIN there is not CppCore, so the
relative prefix no longer names the directory that holds libcapnp-rpc.
The build-tree copy resolves that entry to an absolute directory.

The installed file must not record that directory. A wheel or a conda
package would otherwise carry the build host's pixi path. custom_target
has no install_rpath, and Meson leaves a custom target's run path alone
at install time, so --origin-only writes the prefix bytes and Meson
installs that file. --install does the same write at install time.
Both keep only $ORIGIN-relative entries that stay inside the prefix.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile


def _resolved(entry: str, source_dir: str) -> str:
    for token in ("$ORIGIN", "${ORIGIN}"):
        if entry == token:
            return source_dir
        prefix = token + "/"
        if entry.startswith(prefix):
            return os.path.normpath(os.path.join(source_dir, entry[len(prefix) :]))
    return entry


def _origin_suffix(entry: str) -> str | None:
    for token in ("$ORIGIN", "${ORIGIN}"):
        if entry == token:
            return ""
        prefix = token + "/"
        if entry.startswith(prefix):
            return entry[len(prefix) :]
    return None


def run_path(current: str, source: str, build_root: str) -> str:
    """$ORIGIN, then absolute entries of ``current`` outside ``build_root``."""
    source_dir = os.path.dirname(os.path.realpath(source))
    build = os.path.realpath(build_root) if build_root else ""
    kept = ["$ORIGIN"]
    for entry in current.split(":"):
        if not entry:
            continue
        resolved = _resolved(entry, source_dir)
        if not os.path.isabs(resolved):
            continue
        real = os.path.realpath(resolved)
        if build and (real == build or real.startswith(build + os.sep)):
            continue
        if real not in kept:
            kept.append(real)
    return ":".join(kept)


def install_run_path(current: str) -> str:
    """$ORIGIN, then relative entries that do not leave its directory.

    Absolute directories are the build host and are dropped. An entry
    whose path climbs out of the installed file's directory can leave
    the prefix, so it is dropped too.
    """
    kept = ["$ORIGIN"]
    for entry in current.split(":"):
        if not entry:
            continue
        suffix = _origin_suffix(entry)
        if suffix is None or suffix == "":
            continue
        norm = os.path.normpath(suffix)
        if norm == ".." or norm.startswith(".." + os.sep):
            continue
        if entry not in kept:
            kept.append(entry)
    return ":".join(kept)


def preserve_external_run_path(current: str, build_root: str) -> str:
    """$ORIGIN, safe relative entries, and absolute paths outside build_root.

    Prefix-managed builds (such as EasyBuild --rpath) link shared
    dependencies from sibling module prefixes instead of colocating them
    next to librgpot. Keep those external prefix directories while still
    dropping build-tree paths and escaping relative entries.
    """
    build = os.path.realpath(build_root) if build_root else ""
    kept = ["$ORIGIN"]
    for entry in current.split(":"):
        if not entry:
            continue
        suffix = _origin_suffix(entry)
        if suffix is not None:
            if suffix == "":
                continue
            norm = os.path.normpath(suffix)
            if norm == ".." or norm.startswith(".." + os.sep):
                continue
            if entry not in kept:
                kept.append(entry)
            continue
        if not os.path.isabs(entry):
            continue
        real = os.path.realpath(entry)
        if build and (real == build or real.startswith(build + os.sep)):
            continue
        if real not in kept:
            kept.append(real)
    return ":".join(kept)


def _patchelf() -> str:
    patchelf = shutil.which("patchelf")
    if patchelf is None:
        print("relocate_shipped_library: patchelf is required", file=sys.stderr)
        sys.exit(1)
    return patchelf


def _print_rpath(patchelf: str, path: str) -> str:
    return subprocess.run(
        [patchelf, "--print-rpath", path],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _place(patchelf: str, source: str, dest: str, updated: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(dest)) or ".", exist_ok=True)
    shutil.copy2(source, dest)
    os.chmod(dest, os.stat(dest).st_mode | stat.S_IWUSR)
    subprocess.run(
        [patchelf, "--force-rpath", "--set-rpath", updated, dest], check=True
    )


def _install_dest(dest: str) -> str:
    if os.path.isabs(dest):
        destdir = os.environ.get("DESTDIR", "")
        if destdir:
            return os.path.join(destdir, dest.lstrip(os.sep))
        return dest
    prefix = os.environ.get("MESON_INSTALL_DESTDIR_PREFIX", "")
    if not prefix:
        print(
            "relocate_shipped_library: --install needs MESON_INSTALL_DESTDIR_PREFIX",
            file=sys.stderr,
        )
        sys.exit(1)
    return os.path.join(prefix, dest)


def _dyn(path: str, tag: str) -> str:
    proc = subprocess.run(
        ["readelf", "-d", path],
        check=True,
        capture_output=True,
        text=True,
    )
    needle = f"({tag})"
    for line in proc.stdout.splitlines():
        if needle not in line:
            continue
        start = line.find("[")
        end = line.rfind("]")
        if start >= 0 and end > start:
            return line[start + 1 : end]
    return ""


def check_soversion(source: str) -> int:
    """Retarget a copy whose SONAME is librgpot.so.11.

    This pin sets kCxxSoversion to 11. The filename is an argument, not
    a constant in this script. The installed run path is $ORIGIN and
    contains no absolute directory.
    """
    if shutil.which("readelf") is None:
        print(
            "relocate_shipped_library: readelf was not found; skipping soversion check",
            file=sys.stderr,
        )
        return 77
    patchelf = _patchelf()
    filename = os.path.basename(source)
    soname = _dyn(source, "SONAME")
    if soname != filename:
        print(
            f"relocate_shipped_library: {filename} has SONAME {soname!r}",
            file=sys.stderr,
        )
        return 1
    build_runpath = _dyn(source, "RUNPATH") or _dyn(source, "RPATH")
    if build_runpath.split(":", 1)[0] != "$ORIGIN":
        print(
            f"relocate_shipped_library: {filename} has RUNPATH {build_runpath!r}",
            file=sys.stderr,
        )
        return 1
    tmp = tempfile.mkdtemp(prefix="rgpot-so11-")
    try:
        stamped = os.path.join(tmp, "in.so")
        shutil.copy2(source, stamped)
        os.chmod(stamped, os.stat(stamped).st_mode | stat.S_IWUSR)
        subprocess.run(
            [patchelf, "--set-soname", "librgpot.so.11", stamped],
            check=True,
        )
        build_root = os.path.join(tmp, "build")
        build_dest = os.path.join(build_root, "librgpot.so.11")
        current = _print_rpath(patchelf, source)
        _place(
            patchelf,
            stamped,
            build_dest,
            run_path(current, source, build_root),
        )
        install_dest = os.path.join(tmp, "prefix", "lib", "librgpot.so.11")
        _place(
            patchelf,
            build_dest,
            install_dest,
            install_run_path(_print_rpath(patchelf, build_dest)),
        )
        errors: list[str] = []
        if os.path.basename(build_dest) != "librgpot.so.11":
            errors.append("build filename")
        if os.path.basename(install_dest) != "librgpot.so.11":
            errors.append("install filename")
        for label, path in (("build", build_dest), ("install", install_dest)):
            soname = _dyn(path, "SONAME")
            if soname != "librgpot.so.11":
                errors.append(f"{label} SONAME {soname}")
        build_rp = _dyn(build_dest, "RUNPATH") or _dyn(build_dest, "RPATH")
        install_rp = _dyn(install_dest, "RUNPATH") or _dyn(install_dest, "RPATH")
        if install_rp != "$ORIGIN":
            errors.append(f"install run path {install_rp}")
        if any(part.startswith("/") for part in install_rp.split(":")):
            errors.append("absolute install entry")
        expected_build = run_path(current, source, build_root)
        if build_rp != expected_build:
            errors.append(f"build run path {build_rp} != {expected_build}")
        if not build_rp.startswith("$ORIGIN"):
            errors.append(f"build run path {build_rp}")
        if errors:
            print(
                "relocate_shipped_library: soversion 11 check failed: "
                + "; ".join(errors),
                file=sys.stderr,
            )
            return 1
        print(f"soversion 11 build RUNPATH {build_rp}")
        print(f"soversion 11 install RUNPATH {install_rp}")
        return 0
    finally:
        shutil.rmtree(tmp)


def main() -> int:
    args = sys.argv[1:]
    if args and args[0] == "--check-soversion":
        if len(args) != 2:
            print(
                "usage: relocate_shipped_library.py --check-soversion SOURCE",
                file=sys.stderr,
            )
            return 2
        return check_soversion(args[1])
    mode = "build"
    if args and args[0] in ("--install", "--origin-only"):
        mode = args[0][2:]
        args = args[1:]
    if len(args) != 2:
        print(
            "usage: relocate_shipped_library.py [--install|--origin-only] SOURCE DEST",
            file=sys.stderr,
        )
        return 2
    if mode == "install" and os.environ.get("MESON_INSTALL_DRY_RUN"):
        return 0
    source, dest = args
    if mode == "install":
        dest = _install_dest(dest)
    patchelf = _patchelf()
    current = _print_rpath(patchelf, source)
    if mode in ("install", "origin-only"):
        if os.environ.get("GPRIDGE_PRESERVE_EXTERNAL_RPATH") == "1":
            updated = preserve_external_run_path(
                current, os.environ.get("MESON_BUILD_ROOT", "")
            )
        else:
            updated = install_run_path(current)
    else:
        updated = run_path(current, source, os.environ.get("MESON_BUILD_ROOT", ""))
    _place(patchelf, source, dest, updated)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
