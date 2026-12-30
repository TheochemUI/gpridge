#!/usr/bin/env python3
"""Fail when a copy of the project version disagrees with meson.build.

The version line of project() in meson.build is the source of the version.
Cog writes the copies that sit in a cog block, so the check runs cog over
every tracked file that has one, with scripts/ on the import path.
CITATION.cff, codemeta.json and .zenodo.json hold citation metadata. Cog
writes the CITATION.cff version and cffconvert generates codemeta.json from it
(scripts/gen_codemeta.py). The check compares their version fields and reads
.zenodo.json only when the file exists. Any other occurrence of the
version string fails the check, except the meson.build line, those
fields, a registered native package version field, a published changelog
heading, and a dependency bound such as
>=1.2. Lock files, UPSTREAM.md, the Birkholz provenance note, the vendored SBOM
schemas under tests/integration/sbom-schemas/ and the third-party trees
under subprojects/ and thirdparty/ give other projects' versions, so the
search skips them.

Native package manifests and the Rust package's own lockfile entry carry
literal version fields. The check compares them too; --write updates those
fields and the cog blocks, then regenerates CodeMeta from the citation.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from gen_codemeta import expected_codemeta
from project_version import ROOT, VERSION_LINE, project_version

# Split so that cog does not find a block in this file.
COG_BEGIN = "[[[" + "cog"
COG_END = "[[[" + "end]]]"
CITATION = ROOT / "CITATION.cff"
CITATION_VERSION = re.compile(
    r"version: *(?P<quote>[\"']?)(?P<version>[^\"'\s]+)(?P=quote) *"
)
ZENODO = ROOT / ".zenodo.json"
CODEMETA = ROOT / "codemeta.json"
THIRD_PARTY = ("subprojects/", "thirdparty/", "tests/integration/sbom-schemas/")
LOCK_MANIFESTS = {
    "formal/lean/lake-manifest.json",
    "proofs/lean/lake-manifest.json",
}
UPSTREAM_NOTES = (
    "UPSTREAM.md",
    "packaging/spack/UPSTREAM_PR.md",
    "bench_data/birkholz/PROVENANCE.org",
)
NATIVE_VERSION_FIELDS = {
    "fpm.toml": re.compile(r'^version = "(?P<version>[^"\n]+)"$', re.MULTILINE),
    "rust/gpridge-sys/Cargo.toml": re.compile(
        r'^version = "(?P<version>[^"\n]+)"$', re.MULTILINE
    ),
    "rust/gpridge-sys/Cargo.lock": re.compile(
        r'^\[\[package\]\]\nname = "gpridge-sys"\n'
        r'version = "(?P<version>[^"\n]+)"$',
        re.MULTILINE,
    ),
    "julia/GPRidge.jl/Project.toml": re.compile(
        r'^version = "(?P<version>[^"\n]+)"$', re.MULTILINE
    ),
    "r/gpridge/DESCRIPTION": re.compile(
        r"^Version: (?P<version>\S+)[ \t]*$", re.MULTILINE
    ),
    "packaging/conda/recipe.yaml": re.compile(
        r'^  version: "(?P<version>[^"\n]+)"$', re.MULTILINE
    ),
}


def native_package_errors(version: str, write: bool = False) -> list[str]:
    errors = []
    for name, pattern in NATIVE_VERSION_FIELDS.items():
        path = ROOT / name
        if not path.is_file():
            errors.append(f"{name}: native package version file is missing")
            continue
        text = path.read_text(encoding="utf-8")
        found = list(pattern.finditer(text))
        if len(found) != 1:
            errors.append(
                f"{name}: expected one package version field, found {len(found)}"
            )
            continue
        match = found[0]
        if match["version"] == version:
            continue
        if write:
            start, end = match.span("version")
            path.write_text(text[:start] + version + text[end:], encoding="utf-8")
        else:
            errors.append(
                f"{name}: version {match['version']!r}, meson.build has {version!r}"
            )
    return errors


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


def codemeta_errors(version: str) -> list[str]:
    if not CODEMETA.is_file():
        return ["codemeta.json: missing file"]
    found = json.loads(CODEMETA.read_text(encoding="utf-8")).get("version")
    if found == version:
        return []
    return [f"codemeta.json: version {found!r}, meson.build has {version!r}"]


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
    model_version = re.escape(version)
    if re.search(rf"pet-mad-(?:s|xs)-v{model_version}\.(?:pt|ckpt)", line):
        return True
    if name == "scripts/prepare_petmad_assets.py":
        return (
            re.fullmatch(
                rf'\s*PETMAD_VERSION\s*=\s*"{model_version}"\s*',
                line,
            )
            is not None
        )
    if name in (
        "python/tests/test_prepare_petmad_assets.py",
        "bench_data/petmad/manifest.json",
    ):
        return line.strip() == f'"version": "{version}",'
    if name == "benchmarks/README.md":
        return f"PET-MAD s v{version}" in line
    if name == "bench_data/baker/manifest.json":
        return (
            re.fullmatch(
                rf'\s*"pet_mad_version": "v{model_version}",?',
                line,
            )
            is not None
            or re.fullmatch(
                rf'\s*"checkpoint_url": "https://huggingface\.co/lab-cosmo/pet-mad/'
                rf'resolve/v{model_version}/models/pet-mad-v{model_version}\.ckpt",?',
                line,
            )
            is not None
        )
    if name == "meson.build":
        return VERSION_LINE.fullmatch(line) is not None
    if name == "CHANGELOG.md":
        plain_heading = rf"## {re.escape(version)} - \d{{4}}-\d{{2}}-\d{{2}}"
        return (
            line.startswith(f"## [{version}]")
            or re.fullmatch(plain_heading, line) is not None
        )
    if name == "CITATION.cff":
        return (
            CITATION_VERSION.fullmatch(line) is not None
            or re.fullmatch(r"cff-version:\s*[0-9.]+", line.strip()) is not None
        )
    if name == ".zenodo.json":
        return line.strip().rstrip(",") == f'"version": "{version}"'
    if name == "codemeta.json":
        return line.strip().rstrip(",") == f'"version": "{version}"'
    if name in NATIVE_VERSION_FIELDS:
        match = NATIVE_VERSION_FIELDS[name].fullmatch(line)
        return match is not None and match["version"] == version
    if name == "packaging/spack/packages/gpridge/package.py":
        stripped = line.strip()
        return stripped == f'"{version}",' or stripped.startswith(
            f'version("{version}",'
        )
    if name == "packaging/spack/packages/ira/package.py":
        stripped = line.strip()
        return stripped == f'"{version}",' or stripped.endswith(
            f"Meson project {version})."
        )
    if name == "easybuild/uma_dependencies.py":
        return (
            re.fullmatch(
                rf'\s*CAPNPROTO_VERSION\s*=\s*"{re.escape(version)}"\s*',
                line,
            )
            is not None
        )
    if name == "easybuild/test_generate_easyconfig.py":
        return f'("CapnProto", "{version}")' in line
    if name == "tests/integration/test_build_sbom.py":
        return (
            f'{{"nanobind": {{"version": "{version}",' in line
            or f"project('ira', ['c', 'fortran'], version: '{version}')" in line
            or f'{{"name": "ira", "version": "{version}"}}' in line
        )
    if name == "scripts/patches/doxyrest/doxyrest.py":
        return (
            re.fullmatch(
                rf"\s*is_sphinx_tab_aware\s*=\s*sphinx_version\s*>=\s*"
                rf'version\.parse\("{re.escape(version)}"\)\s*',
                line,
            )
            is not None
        )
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
        if (
            name.startswith(THIRD_PARTY)
            or name.endswith(".lock")
            or name in LOCK_MANIFESTS
        ):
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
            if name.startswith("docs/") and (
                text[first:pos].endswith("PET-MAD ")
                or text[first:pos].endswith("PET-MAD-S ")
            ):
                continue
            if name == "CHANGELOG.md" and re.search(
                r"`(?:rgmin|rgsaddle|rgsafemath|rgdesc|rgpot|anneal|readcon)` to `?$",
                text[first:pos],
            ):
                continue
            if name.startswith("tests/") and text[first:pos].endswith("mpmath "):
                continue
            if text[first:pos].endswith(
                ("Cap'n Proto ", "Kernel Tuner ", "=pycapnp= ", "scalapack ", "ira@")
            ):
                continue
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
        help="regenerate the Cog blocks, native package versions, and CodeMeta",
    )
    write = parser.parse_args().write
    version = project_version()
    texts = tracked_text_files()
    cogged = sorted(path for path, text in texts.items() if COG_BEGIN in text)
    errors = []
    status = run_cog(cogged, write)
    if status:
        errors.append(f"cog exited with status {status}")
    elif write:
        CODEMETA.write_text(expected_codemeta(), encoding="utf-8")
    errors += citation_errors(version)
    errors += zenodo_errors(version)
    errors += codemeta_errors(version)
    errors += native_package_errors(version, write)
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
    compared = "CITATION.cff and codemeta.json"
    if ZENODO.is_file():
        compared = "CITATION.cff, codemeta.json and .zenodo.json"
    print(
        f"version {version}: the cog blocks of {len(cogged)} files and the "
        f"version fields of {compared} and {len(NATIVE_VERSION_FIELDS)} native "
        f"package records match meson.build, and no file has "
        "another copy"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
