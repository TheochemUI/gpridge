#!/usr/bin/env python3
"""Fail when a copy of the project version disagrees with meson.build.

The version line of project() in meson.build is the source of the version.
Cog writes the copies that sit in a cog block, so the check runs cog over
every tracked file that has one, with scripts/ on the import path.
CITATION.cff and .zenodo.json hold citation metadata that is edited by
hand, so the check compares their version fields and never writes them; it
reads .zenodo.json only when the file exists. Any other occurrence of the
version string fails the check, except the meson.build line, those two
fields, a published changelog heading, and a dependency bound such as
>=1.2. Lock files, UPSTREAM.md and the third-party trees under subprojects/
and thirdparty/ give other projects' versions, so the search skips them.

With --write, cog rewrites the blocks. The two citation fields are still
only compared, and a hand-written copy still fails.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from project_version import ROOT, VERSION_LINE, project_version

# Split so that cog does not find a block in this file.
COG_BEGIN = "[[[" + "cog"
COG_END = "[[[" + "end]]]"
CITATION = ROOT / "CITATION.cff"
CITATION_VERSION = re.compile(
    r"version: *(?P<quote>[\"']?)(?P<version>[^\"'\s]+)(?P=quote) *"
)
ZENODO = ROOT / ".zenodo.json"
THIRD_PARTY = ("subprojects/", "thirdparty/")
UPSTREAM_NOTES = ("UPSTREAM.md",)


def tracked_text_files() -> dict[Path, str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True
    ).stdout
    texts = {}
    for name in filter(None, out.split(b"\0")):
        path = ROOT / name.decode()
        if not path.is_file():
            continue
        raw = path.read_bytes()
        if b"\0" not in raw[:8192]:
            texts[path] = raw.decode("utf-8", "replace")
    return texts


def run_cog(paths: list[Path], write: bool) -> int:
    command = [sys.executable, "-m", "cogapp", "-r" if write else "--check"]
    command += ["-I", str(ROOT / "scripts")]
    command += [str(path.relative_to(ROOT)) for path in paths]
    return subprocess.run(command, cwd=ROOT).returncode


def citation_errors(version: str) -> list[str]:
    lines = CITATION.read_text(encoding="utf-8").splitlines()
    found = [m["version"] for m in map(CITATION_VERSION.fullmatch, lines) if m]
    if found == [version]:
        return []
    return [f"CITATION.cff: version fields {found!r}, meson.build has {version!r}"]


def zenodo_errors(version: str) -> list[str]:
    if not ZENODO.is_file():
        return []
    found = json.loads(ZENODO.read_text(encoding="utf-8")).get("version")
    if found is None or found == version:
        return []
    return [f".zenodo.json: version {found!r}, meson.build has {version!r}"]


def output_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    begin = text.find(COG_BEGIN)
    while begin >= 0:
        code_end = text.find("]]]", begin + len(COG_BEGIN))
        if code_end < 0:
            break
        end = text.find(COG_END, code_end)
        if end < 0:
            break
        spans.append((code_end + len("]]]"), end))
        begin = text.find(COG_BEGIN, end)
    return spans


def allowed_line(path: Path, line: str, version: str) -> bool:
    name = path.relative_to(ROOT).as_posix()
    if name == "meson.build":
        return VERSION_LINE.fullmatch(line) is not None
    if name == "CHANGELOG.md":
        return line.startswith(f"## [{version}]")
    if name == "CITATION.cff":
        return CITATION_VERSION.fullmatch(line) is not None
    if name == ".zenodo.json":
        return line.strip().rstrip(",") == f'"version": "{version}"'
    return False


def stray_copies(texts: dict[Path, str], version: str) -> list[str]:
    # A version may end a sentence. A dotted or hyphenated continuation
    # (0.7.0.1, v0.7.0-rc.1) is a different token and is not a copy.
    token = re.compile(
        r"(?<![0-9A-Za-z])(?<![0-9]\.)v?"
        + re.escape(version)
        + r"(?![0-9A-Za-z])(?![-.][0-9A-Za-z])"
    )
    hits = []
    for path, text in sorted(texts.items()):
        name = path.relative_to(ROOT).as_posix()
        if name.startswith(THIRD_PARTY) or name.endswith(".lock"):
            continue
        if name in UPSTREAM_NOTES:
            continue
        spans = output_spans(text)
        for match in token.finditer(text):
            pos = match.start()
            if pos and text[pos - 1] in "<>=!~":
                continue
            if any(start <= pos < end for start, end in spans):
                continue
            first = text.rfind("\n", 0, pos) + 1
            last = text.find("\n", pos)
            line = text[first : last if last >= 0 else len(text)]
            if not allowed_line(path, line, version):
                lineno = text.count("\n", 0, pos) + 1
                hits.append(f"{path.relative_to(ROOT)}:{lineno}: {line.strip()}")
    return hits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--write",
        action="store_true",
        help="rewrite the cog blocks instead of checking them",
    )
    write = parser.parse_args().write
    version = project_version()
    texts = tracked_text_files()
    cogged = sorted(path for path, text in texts.items() if COG_BEGIN in text)
    errors = []
    status = run_cog(cogged, write)
    if status:
        errors.append(f"cog exited with status {status}")
    errors += citation_errors(version)
    errors += zenodo_errors(version)
    if write:
        texts = tracked_text_files()
    errors += [
        f"{hit}: a hand-written copy of {version}"
        for hit in stray_copies(texts, version)
    ]
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        return 1
    compared = "CITATION.cff"
    if ZENODO.is_file():
        compared += " and .zenodo.json"
    print(
        f"version {version}: the cog blocks of {len(cogged)} files and the "
        f"version field of {compared} match meson.build, and no file has "
        "another copy"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
