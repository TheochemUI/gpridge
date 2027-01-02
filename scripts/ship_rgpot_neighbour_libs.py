#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Stage the two libraries that rgpot loads beside the object that contains it."""

from __future__ import annotations

import argparse
import filecmp
import shutil
from pathlib import Path


def stage(
    name: str,
    rgpot: Path,
    include: Path,
    built: Path,
    output: Path,
    beside: list[Path],
) -> None:
    vendored = rgpot / "third_party" / name
    lines = (vendored / "PIN").read_text(encoding="utf-8").splitlines()
    headers = []
    for line in lines:
        fields = line.split()
        if fields[:1] == ["path"]:
            headers.extend(Path(h).name for h in fields[1:])
    if not headers:
        raise SystemExit(f"No headers pinned in {vendored / 'PIN'}")
    for header in headers:
        got, expected = include / header, vendored / header
        if (
            not got.is_file()
            or not expected.is_file()
            or not filecmp.cmp(got, expected, shallow=False)
        ):
            raise SystemExit(
                f"{got} does not match the header rgpot compiled against ({expected}). "
                f"Configure with --force-fallback-for={name}"
            )
    for dest in (output, *(directory / output.name for directory in beside)):
        if dest.resolve() != built.resolve():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(built, dest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgpot", type=Path, required=True)
    parser.add_argument(
        "--beside",
        type=Path,
        action="append",
        required=True,
        help="build directory of an object that contains rgpot; repeatable",
    )
    names = ("linkcell", "minimage")
    for name in names:
        for key in ("include", "built", "out"):
            parser.add_argument(f"--{name}-{key}", type=Path, required=True)
    args = parser.parse_args()
    for name in names:
        stage(
            name,
            args.rgpot,
            getattr(args, f"{name}_include"),
            getattr(args, f"{name}_built"),
            getattr(args, f"{name}_out"),
            args.beside,
        )


if __name__ == "__main__":
    main()
