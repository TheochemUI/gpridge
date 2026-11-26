#!/usr/bin/env python3
"""Fail when a changelog fragment cannot reach the release notes.

towncrier collects only the files of the configured directory whose name ends
in `.<type>.md` for a type declared in towncrier.toml; any other file is
dropped without a warning. This check rejects tracked files that sit in a
`newsfragments` directory other than the configured one, and files in the
configured directory without a configured type.
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path
from re import fullmatch

ROOT = Path(__file__).resolve().parents[1]
# towncrier also skips placeholder files such as .gitkeep.
IGNORED = {".gitignore", ".gitkeep", ".keep", "README.md", "template.md"}
ISSUE_OR_ORPHAN = r"(?:[0-9]+|\+[A-Za-z0-9][A-Za-z0-9.-]*)"


def tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [p for p in out.split("\0") if p]


def fragment_name_error(name: str, types: set[str]) -> str | None:
    suffixes = name.split(".")
    if len(suffixes) < 3 or suffixes[-1] != "md" or suffixes[-2] not in types:
        return f"name must end in .<type>.md with type in {sorted(types)}"
    if fullmatch(ISSUE_OR_ORPHAN, ".".join(suffixes[:-2])) is None:
        return "stem must be a numeric issue id or a +orphan topic"
    return None


def main() -> int:
    cfg = tomllib.loads((ROOT / "towncrier.toml").read_text())["tool"]["towncrier"]
    directory = cfg["directory"].rstrip("/")
    types = {t["directory"] for t in cfg["type"]}
    errors = []
    for path in tracked_files():
        parts = Path(path).parts
        in_dir = path.startswith(directory + "/")
        if "newsfragments" in parts[:-1] and not in_dir:
            errors.append(f"{path}: fragments belong in {directory}/")
            continue
        if not in_dir or Path(path).name in IGNORED:
            continue
        if Path(path).parent.as_posix() != directory:
            errors.append(f"{path}: fragments sit directly in {directory}/")
            continue
        error = fragment_name_error(Path(path).name, types)
        if error:
            errors.append(f"{path}: {error}")
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
