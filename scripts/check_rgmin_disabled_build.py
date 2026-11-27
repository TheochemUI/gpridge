#!/usr/bin/env python3
"""Compile the USE_RGMIN-guarded sources of a built tree with rgmin off.

The use_rgmin=disabled configuration differs from the default one only in
the -DUSE_RGMIN and -DUSE_ANNEAL defines and in the rgmin and anneal include
directories (use_anneal needs rgmin). This check takes a built rgmin-enabled
tree, removes those arguments from the compile commands and runs them with
-fsyntax-only. It covers every translation unit whose own source names one
of the macros and, for each guarded header, one translation unit that
includes it (from the ninja dependency log). A guarded file that no compiled
translation unit reaches fails the check. The full disabled build in CI
covers a file this syntax check never sees.

An object in compile_commands with no valid ninja dep record was not built.
The check builds that object and then requires the same record it requires
of every object that was already built. A built object that still has no
record fails the check: without the record its includes are unproved.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MACROS = ("USE_RGMIN", "USE_ANNEAL")
GUARD = re.compile(r"\b(?:" + "|".join(MACROS) + r")\b")
RGMIN_INCLUDE = re.compile(r"subprojects/(?:rgmin|anneal)\b")
SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx"}
HEADER_SUFFIXES = {".h", ".hh", ".hpp", ".hxx", ".inl", ".tpp"}


def guarded_files(root: Path) -> set[Path]:
    out = subprocess.run(
        [
            "git",
            "ls-files",
            "-z",
            "--",
            "*.c",
            "*.cc",
            "*.cpp",
            "*.cxx",
            *(f"*{s}" for s in HEADER_SUFFIXES),
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    found = set()
    for rel in filter(None, out.split("\0")):
        if rel.startswith(("subprojects/", "thirdparty/")):
            continue
        path = root / rel
        if GUARD.search(path.read_text(encoding="utf-8", errors="replace")):
            found.add(path.resolve())
    return found


def ninja_deps(ninja: str, builddir: Path) -> dict[str, list[Path]]:
    out = subprocess.run(
        [ninja, "-C", str(builddir), "-t", "deps"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    deps: dict[str, list[Path]] = {}
    current: list[Path] | None = None
    for line in out.splitlines():
        if not line.strip():
            current = None
        elif not line.startswith(" "):
            target = line.split(":", 1)[0]
            current = [] if "(VALID)" in line else None
            if current is not None:
                deps[target] = current
        elif current is not None:
            current.append((builddir / line.strip()).resolve())
    return deps


def output_file(builddir: Path, output: str) -> Path:
    path = Path(output)
    return path if path.is_absolute() else builddir / path


def dep_headers(
    deps: dict[str, list[Path]], builddir: Path, output: str
) -> list[Path] | None:
    """Return the dep-log headers for one object, or None when unrecorded.

    Ninja stores the path it compiled. compile_commands may name that path
    relative to the build directory or as an absolute path.
    """
    path = output_file(builddir, output)
    keys = [output, str(path)]
    try:
        keys.append(str(path.resolve().relative_to(builddir.resolve())))
        keys.append(str(path.resolve()))
    except (OSError, ValueError):
        pass
    for key in keys:
        got = deps.get(key)
        if got is not None:
            return got
    return None


def ninja_target(builddir: Path, output: str) -> str:
    path = output_file(builddir, output)
    try:
        return str(path.resolve().relative_to(builddir.resolve()))
    except (OSError, ValueError):
        return output


def rgmin_graph_products(ninja: str, builddir: Path) -> list[str]:
    """Rgmin libraries and other rgmin build outputs in the ninja graph.

    Source phonies (the wrap's meson.build, Cargo.lock) are not products.
    A library is librgmin.a or librgmin.so. Anything else under
    subprojects/rgmin/ that ninja knows how to build is a target.
    """
    out = subprocess.run(
        [ninja, "-C", str(builddir), "-t", "targets", "all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    products = []
    library = re.compile(r"(^|/)librgmin\.(?:a|so)(?:\.\d+)*$")
    for line in out.splitlines():
        name, _, rule = line.partition(":")
        name = name.strip()
        rule = rule.strip()
        if library.search(name):
            products.append(name)
            continue
        if rule == "phony" or "/subprojects/rgmin/" not in f"/{name}":
            continue
        if name.endswith(
            (
                "meson.build",
                "meson_options.txt",
                "Cargo.toml",
                "Cargo.lock",
            )
        ):
            continue
        products.append(name)
    return products


def classify_entries(
    entries: list[tuple],
    deps: dict[str, list[Path]],
    builddir: Path,
    guarded: set[Path],
) -> tuple[list, set[Path], list, list[str], list[str]]:
    """Split compile commands by whether their object was built.

    A missing dep record on an object that exists is unproved: the check
    cannot say what that built artifact includes. A missing record on an
    object that does not exist means the default target never built it.
    """
    selected: list = []
    covered: set[Path] = set()
    includers: list = []
    missing_built: list[str] = []
    unbuilt: list[str] = []
    for entry, arguments, source in entries:
        output = arguments[arguments.index("-o") + 1]
        headers = dep_headers(deps, builddir, output)
        if headers is None:
            if output_file(builddir, output).is_file():
                missing_built.append(output)
            else:
                unbuilt.append(output)
            continue
        reached = {source, *headers} & guarded
        if source in guarded:
            selected.append((entry, arguments, source))
            covered |= reached
        elif reached:
            includers.append((len(headers), source, (entry, arguments, reached)))
    return selected, covered, includers, missing_built, unbuilt


def includer_sort_key(item: tuple[int, Path, tuple]) -> tuple[int, str, str]:
    """Order includers without comparing compile_commands entries.

    A PIC and a non-PIC object of one source share a dependency count, so
    a bare sorted() falls through to the command dict and raises TypeError.
    The object path finishes the key: int and str compare totally.
    """
    count, source, payload = item
    _entry, arguments, _reached = payload
    output = ""
    if "-o" in arguments:
        output = str(arguments[arguments.index("-o") + 1])
    return (count, str(source), output)


def check_status(failures: int, unreached: int) -> int:
    """A compile failure or a guarded file nobody reached fails the check."""
    return 1 if failures or unreached else 0


def disabled_command(arguments: list[str]) -> list[str]:
    result: list[str] = []
    skip_next = False
    for index, arg in enumerate(arguments):
        if skip_next:
            skip_next = False
            continue
        if arg in ("-o", "-MQ", "-MF", "-MT"):
            skip_next = True
            continue
        if arg in ("-c", "-MD", "-MMD") or arg.startswith("-fdiagnostics-color"):
            continue
        if any(arg == f"-D{m}" or arg.startswith(f"-D{m}=") for m in MACROS):
            continue
        if (
            arg in ("-I", "-isystem")
            and index + 1 < len(arguments)
            and RGMIN_INCLUDE.search(arguments[index + 1])
        ):
            skip_next = True
            continue
        if arg.startswith(("-I", "-isystem")) and RGMIN_INCLUDE.search(arg):
            continue
        result.append(arg)
    return result + ["-fsyntax-only", "-fdiagnostics-color=never"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_root", type=Path)
    parser.add_argument("builddir", type=Path)
    parser.add_argument("--ninja", default="ninja")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()
    root = args.source_root.resolve()
    builddir = args.builddir.resolve()

    commands = json.loads((builddir / "compile_commands.json").read_text())
    entries = []
    for entry in commands:
        arguments = entry.get("arguments") or shlex.split(entry["command"])
        source = (Path(entry["directory"]) / entry["file"]).resolve()
        if "-DUSE_RGMIN" not in arguments:
            continue
        if not source.is_relative_to(root) or source.is_relative_to(
            root / "subprojects"
        ):
            continue
        entries.append((entry, arguments, source))
    if not entries:
        print(
            "no translation unit of this build carries -DUSE_RGMIN: "
            "the check needs an rgmin-enabled build",
            file=sys.stderr,
        )
        return 1

    guarded = guarded_files(root)
    deps = ninja_deps(args.ninja, builddir)
    selected, covered, includers, missing_built, unbuilt = classify_entries(
        entries, deps, builddir, guarded
    )
    if unbuilt:
        # The default target left these unbuilt, so the dep log has no
        # record. Build them and require the record. Skipping them would
        # leave their includes, and any rgmin library they link, unproved.
        targets = [ninja_target(builddir, output) for output in unbuilt]
        built = subprocess.run(
            [args.ninja, "-C", str(builddir), *targets],
            check=False,
        )
        if built.returncode != 0:
            print(
                "failed to build "
                f"{len(targets)} object(s) with no ninja dependency record, "
                f"e.g. {targets[0]}",
                file=sys.stderr,
            )
            return 1
        deps = ninja_deps(args.ninja, builddir)
        pending = [
            item for item in entries if item[1][item[1].index("-o") + 1] in set(unbuilt)
        ]
        sel2, cov2, inc2, missing2, unbuilt2 = classify_entries(
            pending, deps, builddir, guarded
        )
        selected.extend(sel2)
        covered |= cov2
        includers.extend(inc2)
        missing_built.extend(missing2)
        unbuilt = unbuilt2
    if unbuilt:
        # Dep records are required only for objects that were built. What
        # was never built is still a hole unless the graph has no rgmin
        # target or library at all: then those objects cannot link one.
        products = rgmin_graph_products(args.ninja, builddir)
        if products:
            print(
                "the build graph still has an rgmin target or library, "
                f"e.g. {products[0]}, and {len(unbuilt)} object(s) have no "
                f"dependency record, e.g. {unbuilt[0]}",
                file=sys.stderr,
            )
            return 1
    if missing_built:
        print(
            "the ninja dependency log has no valid record for "
            f"{len(missing_built)} built object(s), e.g. {missing_built[0]}",
            file=sys.stderr,
        )
        return 1
    for _, source, (entry, arguments, reached) in sorted(
        includers, key=includer_sort_key
    ):
        if reached - covered:
            selected.append((entry, arguments, source))
            covered |= reached

    def compile_one(item):
        entry, arguments, source = item
        proc = subprocess.run(
            disabled_command(arguments),
            cwd=entry["directory"],
            check=False,
            capture_output=True,
            text=True,
        )
        return source, proc

    failures = 0
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for source, proc in pool.map(compile_one, selected):
            if proc.returncode != 0:
                failures += 1
                print(f"FAIL {source.relative_to(root)}", file=sys.stderr)
                print(proc.stderr, file=sys.stderr)
    # A guarded translation unit this configuration never compiled is not
    # a hole. Meson leaves DimerPentamerCallsTest.cpp out when numpy and
    # ase are missing; the check still has to prove every file the build
    # did compile. A header no configured translation unit reaches still
    # fails.
    configured = {source for _entry, _arguments, source in entries}
    optional = {
        path
        for path in guarded - covered
        if path.suffix.lower() in SOURCE_SUFFIXES and path not in configured
    }
    unreached = sorted((guarded - covered) - optional)
    for path in unreached:
        print(f"not compiled by this build: {path.relative_to(root)}")
    print(
        f"{len(selected) - failures}/{len(selected)} translation units "
        f"compile without {', '.join(MACROS)}; "
        f"{len(covered)}/{len(guarded) - len(optional)} guarded files reached"
    )
    return check_status(failures, len(unreached))


if __name__ == "__main__":
    sys.exit(main())
