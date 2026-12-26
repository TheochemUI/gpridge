#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Build the linkcell and minimage libraries this rgpot pin loads.

librgpot opens liblinkcell and libminimage from the directory of the
librgpot that was mapped. The commits are the ones named in
third_party/linkcell/PIN and third_party/minimage/PIN. gpridge's own
linkcell subproject is an older revision without lc_abi_stamp, so
linkcell is fetched and built at the pinned commit. gpridge's minimage
subproject installs libminimage itself; when its headers equal the ones
rgpot vendors, that library is copied instead of building a second one
under the same installed name.
"""

from __future__ import annotations

import argparse
import filecmp
import shutil
import subprocess
import sys
from pathlib import Path


def pin_table(path: Path) -> dict[str, list[str]]:
    table: dict[str, list[str]] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        parts = raw.split()
        if len(parts) >= 2:
            table[parts[0]] = parts[1:]
    return table


def checkout(url: str, rev: str, dest: Path) -> None:
    if (dest / "Cargo.toml").is_file():
        return
    dest.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(dest), "init", "-q"], check=True)
    subprocess.run(
        ["git", "-C", str(dest), "fetch", "--quiet", "--depth", "1", url, rev],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(dest), "checkout", "--quiet", "FETCH_HEAD"],
        check=True,
    )


def same_header(src: Path, vendored: Path, relative: str) -> None:
    got = src / relative
    expect = vendored / Path(relative).name
    if (
        not got.is_file()
        or not expect.is_file()
        or not filecmp.cmp(got, expect, shallow=False)
    ):
        raise SystemExit(
            f"{got} does not match the header rgpot compiled against ({expect})"
        )


def build_lib(src: Path, cargo: str, filename: str) -> Path:
    subprocess.run(
        [
            cargo,
            "build",
            "--manifest-path",
            str(src / "Cargo.toml"),
            "--release",
            "--locked",
            "--lib",
            # CARGO_TARGET_DIR and build.target-dir would move the library.
            "--target-dir",
            str(src / "target"),
        ],
        check=True,
    )
    built = src / "target" / "release" / filename
    if not built.is_file():
        raise SystemExit(f"cargo did not write {built}")
    return built


def place(built: Path, outputs: list[Path]) -> None:
    for dest in outputs:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.resolve() == built.resolve():
            continue
        shutil.copy2(built, dest)


def one(
    name: str,
    rgpot: Path,
    work: Path,
    cargo: str,
    output: Path,
    beside: Path,
    source: Path | None = None,
    prebuilt: Path | None = None,
) -> None:
    table = pin_table(rgpot / "third_party" / name / "PIN")
    headers = table["path"]
    vendored = rgpot / "third_party" / name
    if prebuilt is not None and source is not None:
        for header in headers:
            same_header(source, vendored, header)
        place(prebuilt, [output, beside / output.name])
        return
    rev = table[name][0]
    url = table["url"][0]
    src = work / f"{name}-{rev}"
    checkout(url, rev, src)
    for header in headers:
        same_header(src, vendored, header)
    built = build_lib(src, cargo, output.name)
    place(built, [output, beside / output.name])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgpot", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--beside", type=Path, required=True)
    parser.add_argument("--cargo", default="cargo")
    parser.add_argument("--linkcell-out", type=Path, required=True)
    parser.add_argument("--minimage-out", type=Path, required=True)
    # A minimage library this build already compiled, and the source tree
    # whose headers it was built from. The headers must equal the ones
    # rgpot vendors; then no second minimage is fetched or built.
    parser.add_argument("--minimage-source", type=Path)
    parser.add_argument("--minimage-built", type=Path)
    args = parser.parse_args()
    if (args.minimage_source is None) != (args.minimage_built is None):
        parser.error("--minimage-source and --minimage-built go together")
    one(
        "linkcell",
        args.rgpot,
        args.work,
        args.cargo,
        args.linkcell_out,
        args.beside,
    )
    one(
        "minimage",
        args.rgpot,
        args.work,
        args.cargo,
        args.minimage_out,
        args.beside,
        args.minimage_source,
        args.minimage_built,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
