#!/usr/bin/env python3
"""Generate deterministic CycloneDX and SPDX build SBOMs from Meson data."""

from __future__ import annotations

import argparse
import configparser
import hashlib
import json
import os
import re
import stat
import subprocess
import tomllib
import uuid
from collections.abc import Callable
from functools import cache
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from license_expression import ExpressionError, get_spdx_licensing

SPDX3_CONTEXT = "https://spdx.org/rdf/3.0.1/spdx-context.jsonld"
TOOL_ID = "https://gpridge.org/tool/gpridge-sbom"
UUID_NAMESPACE = uuid.UUID("d12c991e-e903-5f7d-9718-852ee3cc4955")
AGENT_TYPES = frozenset({"Agent", "Person", "Organization", "SoftwareAgent"})

# Linker search order after any -L directories. /usr/lib64 is the multilib
# location on RPM distributions; omitting it dropped those libraries.
SYSTEM_LIBRARY_DIRECTORIES: tuple[str, ...] = (
    "/usr/lib",
    "/usr/lib64",
    "/usr/lib/x86_64-linux-gnu",
    "/usr/local/lib",
    "/usr/local/lib64",
    "/lib",
    "/lib64",
    "/lib/x86_64-linux-gnu",
)

_LIBRARY_NAME = re.compile(r"^lib(.+?)\.(?:so(?:\..*)?|a|dylib)$")
NOASSERTION = "NOASSERTION"
CURATED = "curated"
SOURCE_TREE_PROPERTY = "gpridge:source-tree-sha256"
ROOT_LICENSE_SOURCE = "project-argument"
UNKNOWN_VERSIONS = frozenset({"", "unknown", "undefined", "noassertion"})
# Meson dependencies the C library provides and reports without a version.
_LIBC_PROVIDED = frozenset({"dl", "threads"})
_GLIBC_RELEASE = re.compile(
    rb"GNU C Library [^\n\0]{0,200}? release version (\d+\.\d+(?:\.\d+)?)"
)
# Licenses of components that ship no license metadata of their own: system
# libraries found through pkg-config or the linker, and code vendored without
# a manifest. Subproject metadata always takes precedence over this table.
_KNOWN_LICENSES = {
    "eigen3": "MPL-2.0",
    "eigen": "MPL-2.0",
    "lapack": "BSD-3-Clause",
    "blas": "BSD-3-Clause",
    "openblas": "BSD-3-Clause",
    "mpfr": "LGPL-3.0-or-later",
    "tbb": "Apache-2.0",
    "libhwy": "Apache-2.0 OR BSD-3-Clause",
    "highway": "Apache-2.0 OR BSD-3-Clause",
    "catch2": "BSL-1.0",
    "gtest": "BSD-3-Clause",
    "gtest_main": "BSD-3-Clause",
    "benchmark": "Apache-2.0",
    "vesin": "BSD-3-Clause",
    "tomlplusplus": "MIT",
    "eindir-core": "MIT",
    "rgsaddle": "MIT",
    "dlpk": "Apache-2.0",
    "nanobind": "BSD-3-Clause",
    "robin-map": "MIT",
}
# Crates compiled into an in-tree Cargo archive. They are not Meson
# subprojects, so their parent component activates them.
_STATIC_COMPONENT_METADATA = (
    ("eindir-core", "eindir-core", ("anneal-core",)),
    ("rgsaddle", "rgsaddle", ("anneal-core",)),
    ("dlpk", "dlpk", ("anneal-core",)),
)
# Code a subproject vendors as a single generated source. The version is the
# marker line in that file, relative to the owning subproject directory.
_VENDORED_VERSION_MARKERS = {
    "vesin": (
        "third_party/vesin/vesin-single-build.cpp",
        re.compile(r"^//\s*vesin version:\s*(\S+)\s*$", re.M),
    ),
}
# Pre-SPDX license names that Meson project() calls still carry.
_LEGACY_LICENSE_NAMES = {
    "MPL2": "MPL-2.0",
    "Apache2": "Apache-2.0",
    "BSD3": "BSD-3-Clause",
    "Boost": "BSL-1.0",
}
# First-line titles of license texts that name exactly one SPDX license.
_LICENSE_FILE_TITLES = (
    (re.compile(r"^MIT License\b"), "MIT"),
    (re.compile(r"^Apache License,? Version 2\.0\b"), "Apache-2.0"),
    (re.compile(r"^Mozilla Public License,? Version 2\.0\b", re.I), "MPL-2.0"),
    (re.compile(r"^BSD 3-Clause License\b"), "BSD-3-Clause"),
    (re.compile(r"^BSD 2-Clause License\b"), "BSD-2-Clause"),
    (re.compile(r"^Boost Software License - Version 1\.0\b"), "BSL-1.0"),
)
_LICENSE_FILE_NAMES = ("LICENSE", "LICENSE.txt", "LICENSE.md", "LICENCE", "COPYING")
_WRAP_SECTIONS = ("wrap-git", "wrap-file", "wrap-hg", "wrap-svn")


class InvalidLicenseExpression(ValueError):
    """A license that is not an SPDX expression over the SPDX license list."""


_SPDX_LICENSING = get_spdx_licensing()
# The library also resolves aliases ("GPL", deprecated "GPL-2.0+") and
# scancode LicenseRef- keys. Only a current SPDX list identifier counts.
_SPDX_IDENTIFIERS = frozenset(
    symbol.key.lower()
    for symbol in _SPDX_LICENSING.known_symbols.values()
    if not symbol.key.startswith("LicenseRef-")
)
_SPDX_OPERATORS = frozenset({"and", "or", "with"})


def checked_license(expression: str, origin: str) -> str:
    """``expression`` as written, once the SPDX grammar and list accept it.

    The license-expression parser checks the grammar. Each identifier, as
    written, has to be a current SPDX license or exception identifier, so
    an alias, a deprecated identifier, and a ``LicenseRef-`` that the
    document does not define are rejected.
    """
    try:
        parsed = _SPDX_LICENSING.parse(expression, validate=True, strict=True)
    except ExpressionError as exc:
        raise InvalidLicenseExpression(
            f"{origin}: {expression!r} is not an SPDX license expression: {exc}"
        ) from exc
    if parsed is None:
        raise InvalidLicenseExpression(f"{origin}: the license expression is empty")
    unlisted = [
        token
        for token in re.findall(r"[^\s()]+", expression)
        if token.lower() not in _SPDX_OPERATORS
        and token.lower() not in _SPDX_IDENTIFIERS
    ]
    if unlisted:
        raise InvalidLicenseExpression(
            f"{origin}: {expression!r} is not an SPDX license expression: "
            f"{', '.join(unlisted)} is not a current SPDX license list identifier"
        )
    return expression


def dependency_license_source(dependency: dict[str, Any]) -> tuple[str, str]:
    """``(license, source)``: the dependency's own metadata, else the table.

    The source is ``dependency-metadata``, ``curated``, or empty with
    ``NOASSERTION``. Metadata that is not an SPDX expression is an error.
    """
    for key in ("license", "license_expression", "licenseExpression"):
        value = dependency.get(key)
        if isinstance(value, str) and value.strip():
            return checked_license(
                value.strip(), f"dependency {dependency.get('name')} {key}"
            ), "dependency-metadata"
    name = dependency.get("name")
    if isinstance(name, str):
        known = _KNOWN_LICENSES.get(name.rsplit("::", 1)[-1].lower())
        if known is not None:
            return known, CURATED
    return NOASSERTION, ""


def dependency_license(dependency: dict[str, Any]) -> str:
    """Return a declared package license, falling back to the curated table."""
    return dependency_license_source(dependency)[0]


def known_license(license_text: str | None) -> bool:
    """False for no license or ``NOASSERTION``; True for a valid expression.

    Anything else raises InvalidLicenseExpression, so no document carries
    it.
    """
    if not license_text or license_text == NOASSERTION:
        return False
    checked_license(license_text, "license")
    return True


def license_fields(license_text: str, source: str) -> tuple[str, str]:
    """``(declared, concluded)`` for one package.

    A license the package's own metadata or license text states is
    declared; this generator draws no conclusion of its own about it. A
    curated license is the project's conclusion for code that declares
    none. The other field is ``NOASSERTION``.
    """
    if not known_license(license_text):
        return NOASSERTION, NOASSERTION
    if not source:
        raise ValueError(f"license {license_text!r} has no recorded source")
    if source == CURATED:
        return NOASSERTION, license_text
    return license_text, NOASSERTION


_MESON_TOKEN = re.compile(
    r"""
    (?P<string>'''.*?'''|'(?:\\.|[^'\\\n])*')
  | (?P<comment>\#[^\n]*)
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<punct>[()\[\]{},:])
  | (?P<space>\s+)
  | (?P<other>.)
    """,
    re.S | re.X,
)


def _meson_tokens(text: str) -> list[tuple[str, str]]:
    return [
        (match.lastgroup or "other", match.group())
        for match in _MESON_TOKEN.finditer(text)
        if match.lastgroup not in {"comment", "space"}
    ]


def _meson_string(token: str) -> str:
    if token.startswith("'''"):
        return token[3:-3]
    return re.sub(r"\\(.)", r"\1", token[1:-1])


def _meson_literal(tokens: list[tuple[str, str]]) -> str | list[str] | None:
    if len(tokens) == 1 and tokens[0][0] == "string":
        return _meson_string(tokens[0][1])
    if (
        len(tokens) >= 2
        and tokens[0] == ("punct", "[")
        and tokens[-1] == ("punct", "]")
    ):
        inner = [item for item in tokens[1:-1] if item != ("punct", ",")]
        if all(kind == "string" for kind, _value in inner):
            return [_meson_string(value) for _kind, value in inner]
    return None


def meson_project_keywords(text: str) -> dict[str, str | list[str]]:
    """Literal keyword arguments of the first ``project()`` call.

    A value that is not a string or a list of strings (an f-string, a
    function call) is left out rather than guessed.
    """
    tokens = _meson_tokens(text)
    start = next(
        (
            index
            for index in range(len(tokens) - 1)
            if tokens[index] == ("ident", "project")
            and tokens[index + 1] == ("punct", "(")
        ),
        None,
    )
    if start is None:
        return {}
    keywords: dict[str, str | list[str]] = {}
    depth = 0
    index = start + 1
    while index < len(tokens):
        kind, value = tokens[index]
        if kind == "punct" and value in "([{":
            depth += 1
        elif kind == "punct" and value in ")]}":
            depth -= 1
            if depth == 0:
                break
        elif (
            depth == 1
            and kind == "ident"
            and index + 1 < len(tokens)
            and tokens[index + 1] == ("punct", ":")
        ):
            index += 2
            nested = 0
            collected: list[tuple[str, str]] = []
            while index < len(tokens):
                item_kind, item = tokens[index]
                if item_kind == "punct" and item in "([{":
                    nested += 1
                elif item_kind == "punct" and item in ")]}":
                    if nested == 0:
                        break
                    nested -= 1
                elif item_kind == "punct" and item == "," and nested == 0:
                    break
                collected.append((item_kind, item))
                index += 1
            literal = _meson_literal(collected)
            if literal is not None:
                keywords[value] = literal
            continue
        index += 1
    return keywords


_LICENSE_TOKEN = re.compile(r"\(|\)|[^\s()]+")


def _strip_outer_parentheses(expression: str) -> str:
    text = expression.strip()
    while text.startswith("(") and text.endswith(")"):
        depth = 0
        for match in _LICENSE_TOKEN.finditer(text):
            depth += {"(": 1, ")": -1}.get(match.group(), 0)
            if depth == 0 and match.end() < len(text):
                return text
        text = text[1:-1].strip()
    return text


def _top_level_terms(expression: str) -> tuple[str, list[str]]:
    """``(operator, operands)`` of an SPDX expression at parenthesis depth 0.

    ``OR`` binds looser than ``AND``, so an expression with a top-level
    ``OR`` is one disjunction. Otherwise its top-level ``AND`` operands are
    returned, each without redundant outer parentheses.
    """
    text = _strip_outer_parentheses(expression)
    splits: dict[str, list[tuple[int, int]]] = {"OR": [], "AND": []}
    depth = 0
    for match in _LICENSE_TOKEN.finditer(text):
        token = match.group()
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
        elif depth == 0 and token.upper() in splits:
            splits[token.upper()].append(match.span())
    operator = "OR" if splits["OR"] else "AND"
    operands: list[str] = []
    start = 0
    for begin, end in splits[operator]:
        operands.append(_strip_outer_parentheses(text[start:begin]))
        start = end
    operands.append(_strip_outer_parentheses(text[start:]))
    return operator, operands


def _license_conjunction(expressions: list[str]) -> str:
    """The SPDX conjunction of several expressions, grouped as written.

    A disjunction operand is parenthesised, so ``A OR B`` and ``C`` become
    ``(A OR B) AND C``. When one expression's ``AND`` operands already
    cover every other expression's, that expression is kept verbatim.
    """
    terms: list[str] = []
    covered: list[tuple[str, list[str]]] = []
    for expression in expressions:
        operator, operands = _top_level_terms(expression)
        own = operands if operator == "AND" else [_strip_outer_parentheses(expression)]
        covered.append((expression.strip(), own))
        for term in own:
            if term not in terms:
                terms.append(term)
    for expression, own in covered:
        if set(terms) <= set(own):
            return expression
    return " AND ".join(
        f"({term})" if _top_level_terms(term)[0] == "OR" else term for term in terms
    )


def _normalise_license(value: str | list[str] | None) -> str | None:
    if value is None:
        return None
    items = [value] if isinstance(value, str) else list(value)
    names = [
        _LEGACY_LICENSE_NAMES.get(item.strip(), item.strip())
        for item in items
        if item.strip()
    ]
    if not names:
        return None
    if len(names) == 1:
        return names[0]
    return _license_conjunction(names)


def wrap_metadata(subprojects: Path, name: str) -> dict[str, str]:
    """The ``[wrap-*]`` section of ``subprojects/<name>.wrap``, if any."""
    wrap = subprojects / f"{name}.wrap"
    if not wrap.is_file():
        return {}
    parser = configparser.ConfigParser(interpolation=None)
    parser.read_string(wrap.read_text(encoding="utf-8"))
    for section in _WRAP_SECTIONS:
        if parser.has_section(section):
            return {"wrap-type": section, **dict(parser[section])}
    return {}


_SPDX_LICENSE_LINE = re.compile(
    r"SPDX-License-Identifier:\s*(.+?)\s*$",
    re.M,
)


def _spdx_expression(text: str) -> str | None:
    """SPDX-License-Identifier headers, joined with AND when several are set.

    One header that is already an expression is kept as written. Several
    headers are a conjunction, which is how SPDX combines repeated tags;
    a header that is a disjunction stays grouped inside it.
    """
    found: list[str] = []
    for match in _SPDX_LICENSE_LINE.finditer(text):
        value = match.group(1).strip().strip("*").strip()
        if value and value not in found:
            found.append(value)
    if not found:
        return None
    if len(found) == 1:
        return found[0]
    return _license_conjunction(found)


def _meson_header_spdx(text: str) -> str | None:
    """The SPDX expression in the comments above the first ``project()``."""
    return _spdx_expression(text.partition("project(")[0])


def _license_file_title(directory: Path) -> str | None:
    for name in _LICENSE_FILE_NAMES:
        path = directory / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        spdx = _spdx_expression(text)
        if spdx:
            return spdx
        lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()][
            :2
        ]
        title = " ".join(lines)
        for pattern, license_id in _LICENSE_FILE_TITLES:
            if pattern.match(title):
                return license_id
    return None


def license_file_copyright(directory: Path) -> str:
    """The ``Copyright`` lines of the first license file, else NOASSERTION."""
    for name in _LICENSE_FILE_NAMES:
        path = directory / name
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = [
            " ".join(line.split())
            for line in text.splitlines()
            if re.match(r"\s*Copyright\b", line)
        ]
        return "\n".join(lines) if lines else NOASSERTION
    return NOASSERTION


def _toml(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def _cargo_manifests(directory: Path) -> list[Path]:
    root = directory / "Cargo.toml"
    manifests = [root] if root.is_file() else []
    members = _toml(root).get("workspace", {}).get("members", [])
    for member in members if isinstance(members, list) else []:
        if isinstance(member, str):
            manifests.extend(sorted(directory.glob(f"{member}/Cargo.toml")))
    return manifests


def cargo_license(directory: Path, crate: str | None) -> str | None:
    """The ``license`` of ``crate`` (or of the root package) in a Cargo tree."""
    manifests = _cargo_manifests(directory)
    workspace = _toml(directory / "Cargo.toml").get("workspace", {})
    workspace_license = workspace.get("package", {}).get("license")
    for manifest in manifests:
        package = _toml(manifest).get("package")
        if not isinstance(package, dict):
            continue
        if crate is not None and package.get("name") != crate:
            continue
        declared = package.get("license")
        if isinstance(declared, dict) and declared.get("workspace") is True:
            declared = workspace_license
        if isinstance(declared, str) and declared.strip():
            return declared.strip()
        if crate is None:
            break
    if crate is None and isinstance(workspace_license, str) and workspace_license:
        return workspace_license
    return None


def cargo_lock_version(directory: Path, crate: str) -> str | None:
    for item in _toml(directory / "Cargo.lock").get("package", []):
        if item.get("name") == crate and isinstance(item.get("version"), str):
            return item["version"]
    return None


class SubprojectMetadata:
    """Versions and licenses read from the subprojects this build configured."""

    def __init__(self, source_root: Path, project: dict[str, Any]) -> None:
        self.source_root = source_root
        self.subprojects = source_root / str(
            project.get("subproject_dir") or "subprojects"
        )
        self.project = project
        self.configured: dict[str, dict[str, Any]] = {}
        for item in project.get("subprojects") or []:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                self.configured[item["name"]] = item

    def directory(self, subproject: str) -> Path:
        wrap = wrap_metadata(self.subprojects, subproject)
        return self.subprojects / wrap.get("directory", subproject)

    def version(self, subproject: str) -> tuple[str, str]:
        """``(version, source)`` for a subproject; source names the metadata."""
        if not subproject:
            return str(self.project.get("version", "")), "meson-project"
        configured = str(self.configured.get(subproject, {}).get("version", ""))
        if configured.strip().lower() not in UNKNOWN_VERSIONS:
            return configured, "meson-project"
        wrap = wrap_metadata(self.subprojects, subproject)
        revision = wrap.get("revision", "").strip()
        if revision and revision.lower() != "head":
            return revision, "wrap-revision"
        return NOASSERTION, ""

    def license(self, subproject: str, crate: str | None = None) -> tuple[str, str]:
        """``(license, source)``; ``NOASSERTION`` when no metadata declares one."""
        if not subproject:
            declared = _normalise_license(self.project.get("license"))
            return (declared, "meson-project") if declared else (NOASSERTION, "")
        directory = self.directory(subproject)
        if crate is not None:
            declared = cargo_license(directory, crate)
            if declared:
                return declared, "cargo-manifest"
        meson_build = directory / "meson.build"
        if meson_build.is_file():
            text = meson_build.read_text(encoding="utf-8")
            keywords = meson_project_keywords(text)
            declared = _normalise_license(keywords.get("license"))
            if declared:
                return declared, "meson-project"
            declared = _meson_header_spdx(text)
            if declared:
                return declared, "spdx-header"
        declared = cargo_license(directory, None)
        if declared:
            return declared, "cargo-manifest"
        declared = _license_file_title(directory)
        if declared:
            return declared, "license-file"
        return NOASSERTION, ""

    def library_version(
        self, name: str, subproject: str, crate: str | None
    ) -> tuple[str, str, str]:
        """``(version, source, reason)`` for one in-tree library."""
        directory = self.directory(subproject) if subproject else self.source_root
        if crate is not None:
            version = cargo_lock_version(directory, crate)
            if version:
                return version, "cargo-lock", ""
            return (
                NOASSERTION,
                "",
                f"{directory.name}/Cargo.lock has no {crate} package",
            )
        marker = _VENDORED_VERSION_MARKERS.get(name)
        if marker is not None and subproject:
            relative, pattern = marker
            path = directory / relative
            text = path.read_text(encoding="utf-8") if path.is_file() else ""
            match = pattern.search(text)
            if match:
                return match.group(1), "vendored-source", ""
            return (
                NOASSERTION,
                "",
                f"{subproject}/{relative} has no {name} version marker",
            )
        version, source = self.version(subproject)
        if version == NOASSERTION:
            return (
                version,
                "",
                f"subproject {subproject} declares no version or wrap revision",
            )
        return version, source, ""

    def library_license(
        self, name: str, subproject: str, crate: str | None
    ) -> tuple[str, str]:
        if name in _VENDORED_VERSION_MARKERS:
            curated = dependency_license({"name": name})
            return curated, "curated" if known_license(curated) else ""
        return self.license(subproject, crate)

    def library_targets(self, targets: list[dict[str, Any]]) -> dict[str, bool]:
        """Whether each subproject builds at least one library target."""
        found: dict[str, bool] = {}
        for record in targets:
            if not isinstance(record, dict):
                continue
            owner = record.get("subproject")
            if isinstance(owner, str) and owner:
                found[owner] = found.get(owner, False) or str(
                    record.get("type", "")
                ).endswith("library")
        return found


def canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def content_addressed(
    build: Callable[[str], dict[str, Any]], inputs_digest: str
) -> bytes:
    """A document whose namespace digest is derived from what it records.

    ``build`` renders the document for a namespace digest. The digest is
    SHA-256 over the CycloneDX digest (every build input) and the document
    rendered with an empty namespace, so a different ``created`` time or any
    other change yields a different namespace and identical inputs the same.
    """
    provisional = canonical({"cyclonedx-sha256": inputs_digest, "document": build("")})
    return canonical(build(hashlib.sha256(provisional).hexdigest()))


def read_json(directory: Path, name: str, default: Any) -> Any:
    path = directory / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def source_epoch() -> tuple[str, str]:
    value = os.environ.get("SOURCE_DATE_EPOCH", "").strip() or "0"
    if value.startswith("-") or not value.isdigit():
        raise SystemExit(f"SOURCE_DATE_EPOCH is not a non-negative integer: {value}")
    timestamp = datetime.fromtimestamp(int(value), UTC)
    return value, timestamp.isoformat(timespec="seconds").replace("+00:00", "Z")


# Compiler flags that take an absolute path with no space: -I/path, -L/path.
_ATTACHED_PATH_FLAGS = (
    "-iwithprefixbefore",
    "-iframework",
    "-idirafter",
    "-iwithprefix",
    "-isysroot",
    "-imacros",
    "-include",
    "-iquote",
    "-iprefix",
    "-isystem",
    "-sysroot",
    "-L",
    "-I",
    "-B",
    "-F",
    "-J",
)


def _replace_path(value: str, path: Path, replacement: str) -> str:
    """Replace ``path`` when it is a whole path, including inside a flag.

    The path may sit at the start of the string, after a separator, or
    glued to a compiler flag (``-I/path``, ``-L/path``, ``-isystem/path``).
    Comma-joined linker options count too (``-Wl,-rpath,/path`` and
    ``-Wl,-rpath-link,/path``). A longer directory that merely contains
    the same characters is left alone.
    """
    variants = {str(path), str(path.resolve())}
    flags = "|".join(
        re.escape(flag) for flag in sorted(_ATTACHED_PATH_FLAGS, key=len, reverse=True)
    )
    for variant in sorted(variants, key=len, reverse=True):
        if variant in {"", "/"}:
            continue
        # The lead is consumed and written back. A flag or a separator may
        # sit immediately before the absolute path; a bare path has an empty
        # lead. Lookbehinds stay fixed-width, which the runtime requires.
        pattern = re.compile(
            rf"(?P<lead>{flags}|[,:=\s'\"]|(?<![^/\\]))"
            + re.escape(variant)
            + r"(?=$|[/\\,:\s'\"])"
        )

        def repl(match: re.Match[str], text: str = replacement) -> str:
            return match.group("lead") + text

        value = pattern.sub(repl, value)
    return value


def _home_path() -> Path | None:
    """User home, or None when replacing it would rewrite every absolute path.

    ``HOME=/`` makes ``Path.home()`` return ``/``. Substituting that prefix
    corrupts every path in the document.
    """
    try:
        home = Path.home()
    except (RuntimeError, OSError):
        return None
    try:
        resolved = home.resolve()
    except OSError:
        resolved = home
    if str(home) in {"", "/"} or str(resolved) in {"", "/"}:
        return None
    return home


def _scrub_roots(value: str, source_root: Path, build_root: Path) -> str:
    """Replace this build's roots, the home directory and user path segments."""
    result = _replace_path(value, build_root, "/build")
    result = _replace_path(result, source_root, "/source")
    home = _home_path()
    if home is not None:
        result = _replace_path(result, home, "/home/<user>")
    usernames = sorted(
        {item for item in (os.environ.get("USER"), os.environ.get("USERNAME")) if item}
    )
    for username in usernames:
        result = re.sub(
            rf"(?:(?<=/)|(?<=\\)){re.escape(username)}(?=(?:/|\\|$))",
            lambda match: (
                match.group(0)
                if _in_distribution_root(match.string, match.start(), match.end())
                else "<user>"
            ),
            result,
        )
    return result


# Directories a distribution owns. A path segment under one of them that
# equals the user name (/usr/bin for a user named bin) is not that user's.
_DISTRIBUTION_ROOTS = ("/usr", "/lib", "/lib32", "/lib64", "/libx32", "/bin", "/sbin")


def _in_distribution_root(text: str, start: int, end: int) -> bool:
    """True when the path segment ``text[start:end]`` is in a system tree.

    The path starts after the last separator, quote or ``=`` before the
    segment, and at its first ``/``, so a flag such as ``-I`` is skipped.
    ``/usr/home`` holds user homes on some systems and is not a system tree.
    """
    begin = max(text.rfind(mark, 0, start) for mark in " \t\n,:='\"") + 1
    token = text[begin:end]
    slash = token.find("/")
    if slash < 0:
        return False
    path = token[slash:]
    if path == "/usr/home" or path.startswith("/usr/home/"):
        return False
    return any(
        path == root or path.startswith(root + "/") for root in _DISTRIBUTION_ROOTS
    )


# Absolute paths a document may name as written: the roots _scrub_roots writes
# and distribution directories. Any other absolute path is host-specific.
_PUBLIC_PATH_ROOTS = (
    "/source",
    "/build",
    "/home/<user>",
    "/usr",
    "/lib",
    "/lib32",
    "/lib64",
    "/libx32",
    "/bin",
    "/sbin",
)


def _absolute_path_pattern() -> re.Pattern[str]:
    flags = "|".join(
        re.escape(flag) for flag in sorted(_ATTACHED_PATH_FLAGS, key=len, reverse=True)
    )
    return re.compile(rf"(?P<lead>^|{flags}|[,:=\s'\"])(?P<path>/(?!/)[^\s,:'\"]*)")


_ABSOLUTE_PATH = _absolute_path_pattern()


def redact_paths(text: str) -> str:
    """Replace each host-specific absolute path with ``<path-DIGEST>/name``.

    A path under one of ``_PUBLIC_PATH_ROOTS`` is kept. Any other keeps only
    its last component, behind a digest of its directory, so two files of
    one name in different directories stay distinct. Apply after
    ``_scrub_roots``.
    """

    def placeholder(path: str) -> str:
        if any(
            path == root or path.startswith(root + "/") for root in _PUBLIC_PATH_ROOTS
        ):
            return path
        directory, _sep, name = path.rstrip("/").rpartition("/")
        digest = hashlib.sha256((directory or "/").encode()).hexdigest()[:12]
        return f"<path-{digest}>/{name}"

    # A value that is one absolute path may contain spaces.
    if re.fullmatch(r"/(?!/)[^,:'\"\n]*", text):
        return placeholder(text)
    return _ABSOLUTE_PATH.sub(
        lambda match: match.group("lead") + placeholder(match.group("path")), text
    )


def scrub(value: Any, source_root: Path, build_root: Path) -> Any:
    """``value`` with no host path: roots replaced, other paths redacted.

    The build and source roots, the home directory and user path segments
    are replaced first (``_scrub_roots``); every remaining absolute path
    outside ``_PUBLIC_PATH_ROOTS``, bare or in a flag, is then a
    placeholder (``redact_paths``).
    """
    if isinstance(value, str):
        return redact_paths(_scrub_roots(value, source_root, build_root))
    if isinstance(value, list):
        return [scrub(item, source_root, build_root) for item in value]
    if isinstance(value, dict):
        return {
            key: scrub(item, source_root, build_root) for key, item in value.items()
        }
    return value


SECRET_OPTION_NAME = re.compile(r"token|key|passw(?:or)?d|secret|credential", re.I)
_SECRET_ASSIGNMENT = re.compile(
    r"(?P<name>[A-Za-z_][A-Za-z0-9_.-]*)=(?P<value>[^\s,]*)"
)
# Every option declared in meson_options.txt is listed here and published.
# scalar_eigen changes numerical results, so the build provenance records
# it with simd_baseline.
PROJECT_OPTIONS = (
    "use_mkl",
    "allocator",
    "use_hdf5",
    "use_capnp",
    "use_highs",
    "use_ceres",
    "use_chemfiles",
    "do_install",
    "sbom",
    "with_tests",
    "with_fuzzers",
    "with_drivers",
    "with_python",
    "use_openblas",
    "eigen_use_blas",
    "eigen_blas_libdir",
    "linalg_backend",
    "use_highway",
    "use_openmp",
    "use_stdpar",
    "use_stdpar_gpu",
    "stdpar_gpu_arch",
    "use_openmp_local_oracle",
    "use_readcon",
    "use_readcon_db",
    "use_anneal",
    "use_rgmin",
    "with_ira",
    "ira_libdir",
    "ira_includedir",
    "use_rgpot_xtb",
    "use_rgpot_metatomic",
    "use_rgpot_uma",
    "use_rgpot_mopac",
    "use_rgpot_nwchem",
    "use_lammps",
    "use_cp2k",
    "use_rgpot_skala",
    "use_mpi",
    "use_cutlass",
    "cutlass_include_dir",
    "cutlass_cuda_arch",
    "deterministic_reductions",
    "gp_predict_via_pcg",
    "simd_baseline",
    "scalar_eigen",
    "use_featomic",
    "use_rgdesc",
    "use_rgsafemath",
    "mkl_libdir",
    "onednn_library",
    "scheme2_cuda",
    "scheme2_cuda_arch",
    "enzyme",
)
# Meson built-in, base, and compiler options that shape the binaries.
_MESON_OPTIONS = (
    "buildtype",
    "debug",
    "optimization",
    "default_library",
    "default_both_libraries",
    "warning_level",
    "werror",
    "unity",
    "unity_size",
    "prefer_static",
    "strip",
    "wrap_mode",
    "force_fallback_for",
    "prefix",
    "bindir",
    "libdir",
    "libexecdir",
    "includedir",
    "datadir",
    "b_asneeded",
    "b_coverage",
    "b_lto",
    "b_lto_mode",
    "b_lto_threads",
    "b_lundef",
    "b_ndebug",
    "b_pch",
    "b_pgo",
    "b_pie",
    "b_sanitize",
    "b_staticpic",
    *(
        f"{language}_{suffix}"
        for language in ("c", "cpp", "fortran", "rust", "cuda")
        for suffix in ("std", "args", "link_args")
    ),
    "cpp_eh",
    "cpp_rtti",
    "cpp_debugstl",
)
PUBLISHED_OPTIONS = frozenset((*PROJECT_OPTIONS, *_MESON_OPTIONS))


def _redact_secret_assignments(value: Any) -> Any:
    if isinstance(value, str):
        return _SECRET_ASSIGNMENT.sub(
            lambda match: f"{match.group('name')}=<redacted>"
            if SECRET_OPTION_NAME.search(match.group("name"))
            else match.group(0),
            value,
        )
    if isinstance(value, list):
        return [_redact_secret_assignments(item) for item in value]
    return value


def published_build_options(
    options: list[Any],
    source_root: Path,
    build_root: Path,
    *,
    allowlist: frozenset[str] = PUBLISHED_OPTIONS,
) -> tuple[list[dict[str, Any]], list[str]]:
    """``(published, withheld)``: allowlisted option values, other names.

    An option is published only when its name is allowlisted and does not
    look like a secret. Its value is scrubbed, its host-specific paths are
    redacted, and a ``NAME=value`` whose name looks like a secret keeps only
    the name. Every other option is listed by name alone; a subproject
    option (``sub:name``) is never allowlisted.
    """
    published: list[dict[str, Any]] = []
    withheld: set[str] = set()
    for option in options:
        if not isinstance(option, dict) or not isinstance(option.get("name"), str):
            continue
        name = option["name"]
        if name not in allowlist or SECRET_OPTION_NAME.search(name):
            withheld.add(name)
            continue
        entry = {
            key: option[key] for key in ("name", "section", "machine") if key in option
        }
        entry["value"] = scrub(
            _redact_secret_assignments(option.get("value")), source_root, build_root
        )
        published.append(entry)
    return sorted(published, key=canonical), sorted(withheld)


class GitInspectionError(RuntimeError):
    """Git could not report the state of a source root that is a work tree."""


def _git(root: Path, args: list[str], *, binary: bool = False) -> str | bytes:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            check=False,
            text=not binary,
        )
    except OSError as exc:
        raise GitInspectionError(f"git {' '.join(args)} in {root}: {exc}") from exc
    if completed.returncode != 0:
        stderr = completed.stderr
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", "replace")
        raise GitInspectionError(
            f"git {' '.join(args)} in {root} exited {completed.returncode}: "
            f"{stderr.strip()}"
        )
    return completed.stdout


def _own_git_root(root: Path) -> bool:
    """True when ``root`` is a git work tree, not a directory inside another one.

    A root without its own ``.git`` is a plain source tree. One with ``.git``
    that git cannot inspect, or whose top level is elsewhere, is an error.
    """
    if not (root / ".git").exists():
        return False
    toplevel = _git(root, ["rev-parse", "--show-toplevel"])
    assert isinstance(toplevel, str)
    if Path(toplevel.strip()).resolve() != root.resolve():
        raise GitInspectionError(
            f"{root} has a .git entry but git reports the work tree {toplevel.strip()}"
        )
    return True


def git_provenance(root: Path, fallback: str) -> tuple[str, str]:
    """Return ``(commit, dirty)`` for this source root.

    ``dirty`` is ``"true"`` when a tracked file differs from HEAD, when an
    untracked or ignored build input is present (``untracked_build_inputs``),
    or when the repository has no commit yet. A directory nested in some
    other repository does not inherit that repository's HEAD. A git failure
    raises ``GitInspectionError``; it is never read as a clean tree.
    """
    if not _own_git_root(root):
        return fallback, "false"
    head = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "--verify", "--quiet", "HEAD"],
        capture_output=True,
        check=False,
        text=True,
    )
    if head.returncode != 0 or not head.stdout.strip():
        _git(root, ["status", "--porcelain"])
        return fallback, "true"
    commit = head.stdout.strip()
    status = _git(root, ["status", "--porcelain", "--untracked-files=no"])
    assert isinstance(status, str)
    dirty = bool(status.strip()) or bool(untracked_build_inputs(root))
    return commit, "true" if dirty else "false"


def _tracked_entries(root: Path) -> list[tuple[str, str, str]]:
    """Tracked ``(path, mode, object)`` rows for this source root, path-sorted."""
    if not _own_git_root(root):
        return []
    listed = _git(root, ["ls-files", "-s", "-z"], binary=True)
    assert isinstance(listed, bytes)
    entries: list[tuple[str, str, str]] = []
    for item in listed.split(b"\0"):
        if not item:
            continue
        meta, separator, path = item.partition(b"\t")
        parts = meta.split()
        if not separator or len(parts) < 3:
            raise GitInspectionError(
                f"git ls-files -s in {root}: unreadable row {item!r}"
            )
        try:
            rel = path.decode()
        except UnicodeDecodeError:
            rel = path.decode("utf-8", "surrogateescape")
        entries.append((rel, parts[0].decode(), parts[1].decode()))
    entries.sort(key=lambda row: row[0].encode())
    return entries


# Files that Meson, the compilers, Cargo or the Python build read when they
# sit in the source tree. An untracked or ignored one changes the build
# without changing any tracked path.
BUILD_INPUT_SUFFIXES = frozenset(
    {
        ".c",
        ".cc",
        ".cpp",
        ".cxx",
        ".c++",
        ".h",
        ".hh",
        ".hpp",
        ".hxx",
        ".h++",
        ".inl",
        ".ipp",
        ".tpp",
        ".tcc",
        ".f",
        ".for",
        ".f90",
        ".f95",
        ".f03",
        ".f08",
        ".cu",
        ".cuh",
        ".rs",
        ".py",
        ".pyx",
        ".pxd",
        ".in",
        ".toml",
        ".wrap",
        ".capnp",
        ".ld",
        ".map",
        ".sym",
        ".def",
        ".diff",
        ".patch",
    }
)
BUILD_INPUT_NAMES = frozenset(
    {"meson.build", "meson_options.txt", "meson.options", "Cargo.lock"}
)


def _is_build_input(path: Path) -> bool:
    return path.name in BUILD_INPUT_NAMES or path.suffix.lower() in BUILD_INPUT_SUFFIXES


def _pruned(directory: Path) -> bool:
    """A Meson build directory or an installed environment prefix.

    Their files are outputs or external dependencies, which the document
    records as components, not source inputs.
    """
    return (
        (directory / "meson-private").is_dir()
        or (directory / "pyvenv.cfg").is_file()
        or (directory / "conda-meta").is_dir()
    )


def _walk_source_files(root: Path, *, skip_wrap_checkouts: bool) -> list[str]:
    """Relative paths of the regular files and symlinks under ``root``.

    ``.git``, ``__pycache__``, build directories and environment prefixes
    are skipped. With ``skip_wrap_checkouts``, so are the directories under
    ``subprojects/`` other than ``packagefiles``: Meson downloads them and
    each is its own component.
    """
    found: list[str] = []
    for current, directories, files in os.walk(root):
        here = Path(current)
        kept = []
        for name in directories:
            child = here / name
            if name in {".git", "__pycache__"} or child.is_symlink() or _pruned(child):
                if child.is_symlink():
                    found.append(child.relative_to(root).as_posix())
                continue
            if (
                skip_wrap_checkouts
                and here == root / "subprojects"
                and name != "packagefiles"
            ):
                continue
            kept.append(name)
        directories[:] = sorted(kept)
        for name in files:
            found.append((here / name).relative_to(root).as_posix())
    return sorted(found, key=lambda rel: rel.encode("utf-8", "surrogateescape"))


def _promoted_wrap(root: Path, rel: str) -> bool:
    """An untracked ``subprojects/<name>.wrap`` that Meson promoted.

    Meson copies a wrap from a subproject's own ``subprojects/`` into the
    top level; the copy is that subproject's input, byte for byte.
    """
    path = root / rel
    parts = Path(rel).parts
    if len(parts) != 2 or parts[0] != "subprojects" or path.suffix != ".wrap":
        return False
    content = path.read_bytes()
    return any(
        nested.read_bytes() == content
        for nested in (root / "subprojects").glob(f"*/subprojects/{path.name}")
        if nested.is_file()
    )


def untracked_build_inputs(root: Path) -> list[str]:
    """Untracked or ignored build inputs of a git source root, path-sorted."""
    if not _own_git_root(root):
        return []
    tracked = {rel for rel, _mode, _obj in _tracked_entries(root)}
    return [
        rel
        for rel in _walk_source_files(root, skip_wrap_checkouts=True)
        if rel not in tracked
        and _is_build_input(root / rel)
        and not _promoted_wrap(root, rel)
    ]


def _work_tree_entry(root: Path, rel: str, mode: str, obj: str) -> tuple[str, bytes]:
    """``(kind, content)`` of one source path as it is in the work tree.

    The kind is the git mode the path has on disk (``100644``, ``100755``,
    ``120000``, ``160000``), ``absent`` for a deleted path, or ``other``.
    A symlink's content is its target; a submodule's is its recorded commit.
    """
    if mode == "160000":
        return mode, obj.encode()
    path = root / rel
    try:
        info = path.lstat()
    except FileNotFoundError:
        return "absent", b""
    if stat.S_ISLNK(info.st_mode):
        return "120000", os.fsencode(os.readlink(path))
    if stat.S_ISREG(info.st_mode):
        kind = "100755" if info.st_mode & stat.S_IXUSR else "100644"
        return kind, path.read_bytes()
    return "other", b""


def source_input_paths(root: Path) -> tuple[list[str], str]:
    """The relative paths the source-tree digest covers, and its scope.

    A git work tree contributes its tracked paths and its untracked or
    ignored build inputs (scope ``tracked-tree``). Any other tree, such as
    an unpacked source archive, contributes every file
    (``_walk_source_files``; scope ``source-tree``).
    """
    if _own_git_root(root):
        tracked = [rel for rel, _mode, _obj in _tracked_entries(root)]
        paths = sorted(
            {*tracked, *untracked_build_inputs(root)},
            key=lambda rel: rel.encode("utf-8", "surrogateescape"),
        )
        return paths, "tracked-tree"
    return _walk_source_files(root, skip_wrap_checkouts=False), "source-tree"


def source_digest(root: Path) -> tuple[str, str]:
    """SHA-256 over the source input paths, and the scope name.

    Each path contributes its kind, path, and content, every field
    length-prefixed, so a symlink, an executable, and a regular file with
    the same bytes differ, and no content can mimic an entry boundary.

    The scope is ``tracked-tree`` or ``source-tree`` (``source_input_paths``).
    """
    paths, scope = source_input_paths(root)
    modes = {rel: (mode, obj) for rel, mode, obj in _tracked_entries(root)}
    hasher = hashlib.sha256()
    for rel in paths:
        mode, obj = modes.get(rel, ("", ""))
        kind, content = _work_tree_entry(root, rel, mode, obj)
        for field in (kind.encode(), rel.encode("utf-8", "surrogateescape"), content):
            hasher.update(len(field).to_bytes(8, "big"))
            hasher.update(field)
    return hasher.hexdigest(), scope


def tracked_source_files(root: Path) -> list[Path]:
    paths, _scope = source_input_paths(root)
    return [root / rel for rel in paths]


def _tokens(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _tokens(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tokens(item)


def _string_list(value: Any) -> list[str]:
    if isinstance(value, str):
        return value.split()
    if isinstance(value, list):
        return [item for item in value if isinstance(item, str)]
    return []


def _library_id(path: Path) -> str | None:
    match = _LIBRARY_NAME.match(path.name)
    return match.group(1) if match else None


def _iter_link_tokens(dependency: dict[str, Any]) -> list[str]:
    """Link arguments in document order, then any other absolute library paths."""
    tokens: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            tokens.extend(_string_list(node.get("link_args")))
            for key, item in node.items():
                if key != "link_args":
                    walk(item)
        elif isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, str):
            path = Path(node)
            if node not in tokens and path.is_absolute() and _library_id(path):
                tokens.append(node)

    walk(dependency)
    return tokens


def _search_directories(tokens: list[str], system_dirs: tuple[str, ...]) -> list[Path]:
    """Every ``-L`` directory, then the toolchain's own search directories.

    GNU ld applies each ``-L`` to every ``-l`` regardless of position.
    """
    directories: list[Path] = []
    seen: set[str] = set()
    for token in tokens:
        for flag in _linker_flags(token):
            if flag.startswith("-L") and len(flag) > 2:
                directories.append(Path(flag[2:]))
    directories.extend(Path(item) for item in system_dirs)
    unique: list[Path] = []
    for directory in directories:
        key = os.path.normpath(str(directory))
        if key not in seen:
            seen.add(key)
            unique.append(Path(key))
    return unique


def _linker_flags(token: str) -> list[str]:
    """Flags a compiler-driver token hands to the linker."""
    if token.startswith("-Wl,"):
        return [item for item in token[4:].split(",") if item]
    return [token]


_STATIC_LINK_FLAGS = frozenset({"-Bstatic", "-dn", "-non_shared", "-static"})
_DYNAMIC_LINK_FLAGS = frozenset({"-Bdynamic", "-dy", "-call_shared"})


def _find_in_directories(
    name: str, directories: list[Path], static: bool = False
) -> Path | None:
    """The file GNU ld opens for ``-l<name>`` in these directories.

    In each directory, dynamic mode takes ``lib<name>.so`` (``.dylib`` on
    macOS) before ``lib<name>.a``; ``-Bstatic`` mode takes only the archive.
    ld never opens a versioned ``lib<name>.so.N`` for ``-l``. ``-l:<file>``
    names the file exactly.
    """
    if name.startswith(":"):
        candidates = [name[1:]]
    elif static:
        candidates = [f"lib{name}.a"]
    else:
        candidates = [f"lib{name}.so", f"lib{name}.dylib", f"lib{name}.a"]
    for directory in directories:
        for candidate in candidates:
            path = directory / candidate
            if path.is_file():
                return path.resolve()
    return None


def compiler_search_directories(compilers: dict[str, Any]) -> tuple[str, ...] | None:
    """Library search directories of the compiler that links, or None.

    The C++ (else C) driver Meson recorded is asked with
    ``-print-search-dirs``. None means no compiler is recorded.
    """
    host = compilers.get("host") if isinstance(compilers, dict) else None
    if not isinstance(host, dict):
        return None
    for language in ("cpp", "c"):
        record = host.get(language)
        if not isinstance(record, dict):
            continue
        command = record.get("linker_exelist") or record.get("exelist")
        if not isinstance(command, list) or not command:
            continue
        try:
            completed = subprocess.run(
                [*command, "-print-search-dirs"],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError) as exc:
            raise SystemExit(
                f"cannot read library search directories from {command}: {exc}"
            ) from exc
        for line in completed.stdout.splitlines():
            if line.startswith("libraries:"):
                value = line.split(":", 1)[1].strip().lstrip("=")
                return tuple(
                    os.path.normpath(item) for item in value.split(":") if item
                )
        raise SystemExit(f"{command} -print-search-dirs printed no libraries line")
    return None


def openmp_runtime(compilers: dict[str, Any]) -> tuple[str, ...]:
    """Runtime names ``-fopenmp`` links for the recorded compiler."""
    host = compilers.get("host") if isinstance(compilers, dict) else None
    record = host.get("cpp") or host.get("c") if isinstance(host, dict) else None
    compiler_id = record.get("id") if isinstance(record, dict) else None
    if compiler_id == "gcc":
        return ("gomp",)
    if compiler_id in {"clang", "intel-llvm"}:
        return ("omp",)
    return ("gomp", "omp")


def libc_release(compilers: dict[str, Any]) -> str | None:
    """glibc release of the ``libc.so.6`` the recorded C or C++ driver links.

    The driver names the file with ``-print-file-name``; its release banner
    gives the version. None when there is no driver, no such file, or no
    glibc banner (another C library).
    """
    host = compilers.get("host") if isinstance(compilers, dict) else None
    if not isinstance(host, dict):
        return None
    for language in ("c", "cpp"):
        record = host.get(language)
        command = record.get("exelist") if isinstance(record, dict) else None
        if not isinstance(command, list) or not command:
            continue
        try:
            completed = subprocess.run(
                [*command, "-print-file-name=libc.so.6"],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        path = Path(completed.stdout.strip())
        if not path.is_absolute() or not path.is_file():
            return None
        match = _GLIBC_RELEASE.search(path.read_bytes())
        return match.group(1).decode() if match else None
    return None


def resolve_libraries(
    dependency: dict[str, Any],
    system_dirs: tuple[str, ...] | Callable[[], tuple[str, ...]] = (
        SYSTEM_LIBRARY_DIRECTORIES
    ),
    openmp: tuple[str, ...] = ("gomp", "omp"),
    unresolved: list[str] | None = None,
) -> list[Path]:
    """Resolved libraries in link-argument order, one file per ``-l`` name.

    ``-Bstatic``/``-Bdynamic`` state is applied in argument order. A name the
    model cannot find is appended to ``unresolved`` instead of being dropped.
    """
    tokens = _iter_link_tokens(dependency)
    directories = _search_directories(tokens, ())
    resolved: list[Path] = []
    seen: set[Path] = set()

    def find(name: str, static: bool) -> Path | None:
        path = _find_in_directories(name, directories, static)
        if path is not None:
            return path
        fallback = system_dirs() if callable(system_dirs) else system_dirs
        return _find_in_directories(name, [Path(item) for item in fallback], static)

    def add(path: Path) -> None:
        try:
            resolved_path = path.resolve()
        except OSError:
            return
        if resolved_path.is_file() and resolved_path not in seen:
            seen.add(resolved_path)
            resolved.append(resolved_path)

    def missing(name: str) -> None:
        if unresolved is not None and name not in unresolved:
            unresolved.append(name)

    static = False
    for token in tokens:
        flags = _linker_flags(token)
        # -Bstatic and -l may share one -Wl group. The mode that precedes
        # each -l in that group is the mode that selects the file.
        for flag in flags:
            if flag in _STATIC_LINK_FLAGS:
                static = True
            elif flag in _DYNAMIC_LINK_FLAGS:
                static = False
            elif flag.startswith("-l") and len(flag) > 2:
                found = find(flag[2:], static)
                if found is None:
                    missing(flag)
                else:
                    add(found)
        if token == "-fopenmp":
            for name in openmp:
                found = find(name, static)
                if found is not None:
                    add(found)
                    break
            else:
                missing("-fopenmp")
        elif not token.startswith("-"):
            candidate = Path(token)
            if candidate.is_absolute() and _library_id(candidate):
                add(candidate)
    return resolved


class InTreeArtifactMissing(RuntimeError):
    """An in-tree library was not on disk.

    The generator must not substitute a system library or drop the hash.
    """


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
    except (OSError, ValueError):
        return False
    return True


def _expects_built_library(dependency: dict[str, Any]) -> bool:
    """True when the dependency names a library file, not only a header."""
    for token in _iter_link_tokens(dependency):
        if token.startswith("-l") and not token.startswith("-L") and len(token) > 2:
            return True
        path = Path(token)
        if path.is_absolute() and _library_id(path):
            return True
    depends = dependency.get("depends")
    return isinstance(depends, list) and any(
        isinstance(item, str) and item for item in depends
    )


def dependency_is_in_tree(dependency: dict[str, Any], build_root: Path | None) -> bool:
    """A subproject, wrap fallback, or other library this build produces."""
    if dependency.get("in_tree") is True:
        return True
    if dependency.get("type") == "internal":
        return True
    depends = dependency.get("depends")
    if isinstance(depends, list) and any(
        isinstance(item, str) and item for item in depends
    ):
        return True
    if build_root is None:
        return False
    for token in _iter_link_tokens(dependency):
        path = Path(token)
        if path.is_absolute() and _library_id(path) and _within(path, build_root):
            return True
    return False


def in_tree_libraries(
    dependency: dict[str, Any],
    build_root: Path | None,
    targets: dict[str, list[Path]] | None = None,
) -> list[Path]:
    """Libraries this build produces for one dependency.

    System directories are not searched. A named library that is not on
    disk raises InTreeArtifactMissing.
    """
    name = dependency.get("name")
    label = name if isinstance(name, str) and name else "dependency"
    missing: list[str] = []
    found: list[Path] = []
    seen: set[Path] = set()

    def add_existing(path: Path) -> None:
        try:
            resolved = path.resolve()
        except OSError:
            missing.append(str(path))
            return
        if resolved in seen:
            return
        if resolved.is_file() and _library_id(resolved):
            seen.add(resolved)
            found.append(resolved)
            return
        if _library_id(path):
            missing.append(str(path))

    if targets is not None:
        for ident in dependency.get("depends") or []:
            if not isinstance(ident, str) or not ident:
                continue
            recorded = targets.get(ident)
            if not recorded:
                missing.append(f"target {ident}")
                continue
            for output in recorded:
                add_existing(Path(output))

    tokens = _iter_link_tokens(dependency)
    directories: list[Path] = []
    for token in tokens:
        if token.startswith("-L") and len(token) > 2:
            directories.append(Path(token[2:]))
    for token in tokens:
        if token.startswith("-l") and not token.startswith("-L") and len(token) > 2:
            # Only the dependency's own link directories. Never /usr.
            found_path = _find_in_directories(token[2:], directories)
            if found_path is None:
                missing.append(f"-l{token[2:]}")
            else:
                if build_root is not None and not _within(found_path, build_root):
                    missing.append(f"-l{token[2:]} resolved outside the build tree")
                else:
                    add_existing(found_path)
        elif token == "-fopenmp":
            continue
        else:
            path = Path(token)
            if not (path.is_absolute() and _library_id(path)):
                continue
            if build_root is not None and not _within(path, build_root):
                missing.append(f"not in the build tree: {path}")
            else:
                add_existing(path)

    if missing or (_expects_built_library(dependency) and not found):
        detail = "; ".join(missing) if missing else "no in-tree library file"
        raise InTreeArtifactMissing(
            f"in-tree SBOM artifact for {label} is missing: {detail}. "
            "Refusing to hash a system library or to omit the hash."
        )
    return found


def _artifact_candidates(
    dependency: dict[str, Any],
    system_dirs: tuple[str, ...] | Callable[[], tuple[str, ...]] = (
        SYSTEM_LIBRARY_DIRECTORIES
    ),
    build_root: Path | None = None,
    targets: dict[str, list[Path]] | None = None,
    openmp: tuple[str, ...] = ("gomp", "omp"),
) -> list[Path]:
    if dependency_is_in_tree(dependency, build_root):
        return in_tree_libraries(dependency, build_root, targets)
    return resolve_libraries(dependency, system_dirs, openmp=openmp)


def primary_library(dependency: dict[str, Any], libraries: list[Path]) -> Path | None:
    """The library named by the dependency, otherwise the first ``-l`` argument.

    Alphabetical order is not a selector: ``libgmp`` sorts before ``libmpfr``,
    and ``libgtest`` sorts before ``libgtest_main``.
    """
    if not libraries:
        return None
    by_id: dict[str, list[Path]] = {}
    for path in libraries:
        ident = _library_id(path)
        if ident:
            by_id.setdefault(ident, []).append(path)
    name = dependency.get("name")
    if isinstance(name, str) and name:
        short = name.rsplit("::", 1)[-1]
        for ident, paths in by_id.items():
            if ident == short:
                return paths[0]
        for ident, paths in by_id.items():
            if ident.lower() == short.lower():
                return paths[0]
    for token in _iter_link_tokens(dependency):
        if token.startswith("-l") and not token.startswith("-L") and len(token) > 2:
            paths = by_id.get(token[2:])
            if paths:
                return paths[0]
        candidate = Path(token)
        if candidate.is_absolute() and candidate.is_file():
            try:
                resolved = candidate.resolve()
            except OSError:
                continue
            for path in libraries:
                if path == resolved:
                    return path
    return libraries[0]


def _has_library_link(dependency: dict[str, Any]) -> bool:
    for token in _iter_link_tokens(dependency):
        if token == "-fopenmp":
            return True
        if token.startswith("-l") and not token.startswith("-L") and len(token) > 2:
            return True
        path = Path(token)
        if path.is_absolute() and _library_id(path):
            return True
    return False


def relative_filename(scrubbed: str) -> str:
    """SPDX 2.3 fileName: a relative path, never an absolute path or a URI."""
    text = scrubbed.replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    drive = re.match(r"^[A-Za-z]:(.*)$", text)
    if drive:
        text = drive.group(1)
    text = text.lstrip("/")
    if "://" in text:
        text = text.split("://", 1)[1].lstrip("/")
    return text or "unknown"


def file_entry(path: Path, source_root: Path, build_root: Path) -> dict[str, str]:
    """A hashed artifact. SPDX 2.3 requires SHA-1 on every file."""
    data = path.read_bytes()
    scrubbed = str(scrub(str(path), source_root, build_root))
    return {
        "path": scrubbed,
        "relative": relative_filename(scrubbed),
        "sha256": hashlib.sha256(data).hexdigest(),
        "sha1": hashlib.sha1(data).hexdigest(),
    }


def package_verification_code(entries: list[dict[str, str]]) -> str:
    """SPDX 2.3 section 7.9: SHA-1 of the sorted, concatenated file SHA-1s."""
    joined = "".join(sorted(entry["sha1"] for entry in entries))
    return hashlib.sha1(joined.encode("ascii")).hexdigest()


def _safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9.-]+", "-", value).strip("-.")
    return cleaned or "component"


def purl(name: str, version: str) -> str:
    """Package URL; an unknown version is left out rather than spelled out."""
    if version.strip().lower() in UNKNOWN_VERSIONS:
        return f"pkg:generic/{name}"
    return f"pkg:generic/{name}@{version}"


def collect_components(
    dependencies: list[dict[str, Any]],
    source_root: Path,
    build_root: Path,
    system_dirs: tuple[str, ...] | Callable[[], tuple[str, ...]] = (
        SYSTEM_LIBRARY_DIRECTORIES
    ),
    targets: dict[str, list[Path]] | None = None,
    *,
    hash_files: bool = True,
    openmp: tuple[str, ...] = ("gomp", "omp"),
    libc: str | None = None,
) -> list[dict[str, Any]]:
    """Meson's resolved dependencies, one component per name.

    A dependency Meson reports without a version is kept. ``dl`` and
    ``threads`` take ``libc``, the release of the C library the compiler
    links, when it is known; any other has version ``NOASSERTION`` and the
    reason. ``hash_files=False`` records the same
    components without opening any library (a source distribution).
    """
    components: list[dict[str, Any]] = []
    seen: set[str] = set()
    ordered_deps = sorted(
        (item for item in dependencies if isinstance(item, dict)),
        key=lambda item: str(item.get("name", "")),
    )
    for dependency in ordered_deps:
        name = dependency.get("name")
        version = dependency.get("version")
        if not isinstance(name, str) or not name:
            continue
        if name.lower() in seen:
            continue
        seen.add(name.lower())
        version_reason = ""
        version_source = ""
        if not isinstance(version, str) or version.strip().lower() in UNKNOWN_VERSIONS:
            kind = dependency.get("type")
            version = NOASSERTION
            version_reason = (
                f"Meson reports no version for the {kind} dependency {name}"
                if isinstance(kind, str) and kind
                else f"Meson reports no version for dependency {name}"
            )
            if libc is not None and name in _LIBC_PROVIDED:
                version, version_source, version_reason = libc, "glibc-release", ""
        in_tree = dependency_is_in_tree(dependency, build_root)
        unresolved: list[str] = []
        if not hash_files:
            libraries = []
        elif in_tree:
            libraries = in_tree_libraries(dependency, build_root, targets)
        else:
            libraries = resolve_libraries(
                dependency, system_dirs, openmp=openmp, unresolved=unresolved
            )
        primary = primary_library(dependency, libraries)
        ordered = [primary] if primary is not None else []
        ordered.extend(path for path in libraries if path != primary)
        files: list[dict[str, str]] = []
        for path in ordered:
            files.append(file_entry(path, source_root, build_root))
        license_text, license_source = dependency_license_source(dependency)
        component: dict[str, Any] = {
            "name": name,
            "version": version,
            "purl": purl(name, version),
            "license": license_text,
            "files": files,
            "header_only": not _has_library_link(dependency)
            and dependency.get("type") != "builtin"
            and not _string_list(dependency.get("link_args")),
        }
        if version_reason:
            component["version_reason"] = version_reason
        if version_source:
            component["version_source"] = version_source
        if license_source:
            component["license_source"] = license_source
        if unresolved:
            component["unresolved"] = unresolved
        component["origin"] = "in-tree" if in_tree else "system"
        if files:
            component["artifact"] = files[0]["path"]
            component["sha256"] = files[0]["sha256"]
        components.append(component)
    return components


def static_components(
    metadata: SubprojectMetadata,
    existing: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Crates compiled into an in-tree Cargo archive that the build produced."""
    names = {str(item["name"]).lower() for item in existing}
    parents = {
        str(item["name"]).lower(): item for item in existing if item.get("subproject")
    }
    components: list[dict[str, Any]] = []
    for name, crate, owners in _STATIC_COMPONENT_METADATA:
        if name.lower() in names:
            continue
        parent = next((parents[item] for item in owners if item in parents), None)
        if parent is None:
            continue
        owner = str(parent["subproject"])
        directory = metadata.directory(owner)
        # A lock file also lists inactive features. Only required dependencies
        # belong to this static inventory. Optional crates need build evidence.
        dependency = _toml(directory / "Cargo.toml").get("dependencies", {}).get(crate)
        if isinstance(dependency, dict) and dependency.get("optional") is True:
            continue
        version = cargo_lock_version(directory, crate)
        if version is None:
            continue
        declared = cargo_license(directory, crate)
        license_text = declared or dependency_license({"name": name})
        component = {
            "name": name,
            "version": version,
            "purl": purl(name, version),
            "license": license_text,
            "license_source": "cargo-manifest" if declared else "curated",
            "version_source": "cargo-lock",
            "files": [],
            "header_only": False,
            "origin": "in-tree",
            "subproject": owner,
            "parent": str(parent["name"]),
        }
        if not known_license(license_text):
            component.pop("license_source")
        components.append(component)
    return components


def subproject_components(
    metadata: SubprojectMetadata,
    existing: list[dict[str, Any]],
    targets: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Every configured Meson subproject no other component already covers.

    The list is ``intro-projectinfo.json``'s ``subprojects``: each wrap,
    fallback, and in-tree subproject this build ran.
    """
    covered = {str(item.get("subproject") or "") for item in existing}
    names = {str(item["name"]).lower() for item in existing}
    libraries = metadata.library_targets(targets)
    components: list[dict[str, Any]] = []
    for subproject in sorted(metadata.configured):
        if subproject in covered or subproject.lower() in names:
            continue
        version, version_source = metadata.version(subproject)
        license_text, license_source = metadata.license(subproject)
        component: dict[str, Any] = {
            "name": subproject,
            "version": version,
            "purl": purl(subproject, version),
            "license": license_text,
            "files": [],
            "header_only": not libraries.get(subproject, False),
            "origin": "in-tree",
            "subproject": subproject,
        }
        if version_source:
            component["version_source"] = version_source
        else:
            component["version_reason"] = (
                f"subproject {subproject} declares no version or wrap revision"
            )
        if license_source:
            component["license_source"] = license_source
        components.append(component)
    return components


def _cyclonedx_component(item: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "bom-ref": item["purl"],
        "type": "library",
        "name": item["name"],
        **({} if item["version"] == NOASSERTION else {"version": item["version"]}),
        "purl": item["purl"],
    }
    if item.get("sha256"):
        payload["hashes"] = [{"alg": "SHA-256", "content": item["sha256"]}]
    if known_license(item["license"]):
        payload["licenses"] = [{"expression": item["license"]}]
    properties: list[dict[str, str]] = []
    if item.get("artifact"):
        properties.append({"name": "gpridge:artifact-path", "value": item["artifact"]})
    if item.get("header_only"):
        properties.append({"name": "gpridge:header-only", "value": "true"})
    if item.get("origin"):
        properties.append(
            {"name": "gpridge:artifact-origin", "value": str(item["origin"])}
        )
    if item.get("subproject"):
        properties.append(
            {"name": "gpridge:meson-subproject", "value": str(item["subproject"])}
        )
    if item.get("version_source"):
        properties.append(
            {"name": "gpridge:version-source", "value": str(item["version_source"])}
        )
    if item.get("license_source"):
        properties.append(
            {"name": "gpridge:license-source", "value": str(item["license_source"])}
        )
    if item.get("version_reason"):
        properties.append(
            {
                "name": "gpridge:version-unknown-reason",
                "value": str(item["version_reason"]),
            }
        )
    if item.get("unresolved"):
        properties.append(
            {
                "name": "gpridge:unresolved-link-names",
                "value": json.dumps(item["unresolved"], separators=(",", ":")),
            }
        )
    if item.get("files"):
        properties.append(
            {
                "name": "gpridge:resolved-files",
                "value": json.dumps(
                    [
                        {"path": entry["relative"], "sha256": entry["sha256"]}
                        for entry in item["files"]
                    ],
                    sort_keys=True,
                    separators=(",", ":"),
                ),
            }
        )
    if item.get("header_sha256"):
        properties.append(
            {"name": "gpridge:header-sha256", "value": str(item["header_sha256"])}
        )
    if properties:
        payload["properties"] = properties
    return payload


def dependency_graph(
    components: list[dict[str, Any]],
) -> tuple[list[str], dict[str, dict[str, list[Any]]]]:
    """``(top_level, edges)`` from the resolved libraries and owning archives.

    A component contains only its own artifact, the first of its files.
    Another resolved library is a link dependency: on the component whose
    artifact it is, else on the file itself. A component with a ``parent``
    (a crate compiled into that archive, or code that parent vendors) is a
    dependency of the parent; every other component is a direct dependency
    of the root. ``edges[name]`` has ``contains`` and ``files`` (file
    entries) and ``packages`` (component names).
    """
    owners: dict[str, str] = {}
    for item in components:
        if item["files"]:
            owners.setdefault(item["files"][0]["relative"], item["name"])
    edges: dict[str, dict[str, list[Any]]] = {
        item["name"]: {"contains": [], "packages": [], "files": []}
        for item in components
    }
    for item in components:
        node = edges[item["name"]]
        parent = item.get("parent")
        if parent:
            edges[parent]["packages"].append(item["name"])
        for position, entry in enumerate(item["files"]):
            owner = item["name"] if position == 0 else owners.get(entry["relative"])
            if owner == item["name"]:
                node["contains"].append(entry)
            elif owner is None:
                node["files"].append(entry)
            elif owner not in node["packages"]:
                node["packages"].append(owner)
    top_level = [item["name"] for item in components if not item.get("parent")]
    return top_level, edges


def cyclonedx_document(
    name: str,
    version: str,
    license_text: str,
    components: list[dict[str, Any]],
    properties: list[dict[str, str]],
    source_digest_value: str,
) -> dict[str, Any]:
    payload = {
        "name": name,
        "version": version,
        "components": components,
        "properties": properties,
        "source": source_digest_value,
    }
    top_level, edges = dependency_graph(components)
    purls = {item["name"]: item["purl"] for item in components}
    file_components: dict[str, dict[str, Any]] = {}
    depends_on: dict[str, list[str]] = {}
    for item in components:
        node = edges[item["name"]]
        targets = [purls[other] for other in node["packages"]]
        for entry in node["files"]:
            file_ref = f"file:{entry['relative']}"
            file_components.setdefault(
                file_ref,
                {
                    "bom-ref": file_ref,
                    "type": "file",
                    "name": entry["relative"],
                    "hashes": [
                        {"alg": "SHA-256", "content": entry["sha256"]},
                        {"alg": "SHA-1", "content": entry["sha1"]},
                    ],
                },
            )
            targets.append(file_ref)
        if targets:
            depends_on[item["purl"]] = targets
    serial = uuid.uuid5(UUID_NAMESPACE, canonical(payload).decode()).urn
    return {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": serial,
        "version": 1,
        "metadata": {
            "component": {
                "bom-ref": f"pkg:generic/{name}@{version}",
                "type": "library",
                "name": name,
                "version": version,
                **(
                    {"licenses": [{"expression": license_text}]}
                    if known_license(license_text)
                    else {}
                ),
                "properties": properties,
            }
        },
        "components": [_cyclonedx_component(item) for item in components]
        + list(file_components.values()),
        "dependencies": [
            {
                "ref": f"pkg:generic/{name}@{version}",
                "dependsOn": [purls[item] for item in top_level],
            },
            *(
                {"ref": ref, "dependsOn": targets}
                for ref, targets in depends_on.items()
            ),
        ],
    }


def _package_checksum(digest: str) -> list[dict[str, str]]:
    return [{"algorithm": "SHA256", "checksumValue": digest}]


def source_tree_statement(digest: str, scope: str) -> str:
    """The root annotation that carries the source-tree digest.

    The digest is this generator's own encoding of the source input paths,
    not the checksum of any file or archive, so it is never a package hash.
    """
    return (
        f"{SOURCE_TREE_PROPERTY}={digest} gpridge:source-digest-scope={scope}. "
        "SHA-256 over the gpridge source-tree encoding (each source input "
        "path's git mode, path and content, length-prefixed); it is not the "
        "checksum of a distributed file."
    )


PROVENANCE_PREFIX = "gpridge build provenance: "
_SOURCE_TREE_PROPERTIES = frozenset(
    {SOURCE_TREE_PROPERTY, "gpridge:source-digest-scope"}
)


def provenance_statement(properties: list[dict[str, str]]) -> str:
    """The CycloneDX metadata properties as one SPDX annotation statement.

    SPDX 2.3 and 3.0.1 have no field for the build commit, options,
    compilers or inventory, so they carry the same name-value pairs as
    JSON after ``PROVENANCE_PREFIX``. The source-tree digest and its scope
    are left out: ``source_tree_statement`` already annotates them.
    """
    return PROVENANCE_PREFIX + json.dumps(
        {
            item["name"]: item["value"]
            for item in properties
            if item["name"] not in _SOURCE_TREE_PROPERTIES
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def spdx2_document(
    name: str,
    version: str,
    license_text: str,
    components: list[dict[str, Any]],
    created: str,
    namespace_digest: str,
    source_digest_value: str,
    source_scope: str,
    *,
    copyright_text: str,
    provenance: str,
) -> dict[str, Any]:
    """SPDX 2.3 JSON.

    Every license and copyright field is written, ``NOASSERTION`` when it is
    unknown: SPDX 2.3 reads an absent one the same way, but SPDX 2.2
    requires them. Only the root's copyright is known, from its license
    file; the generator does not analyse any file's contents.
    """
    root_id = f"SPDXRef-Package-{_safe_id(name)}"
    root_declared, root_concluded = license_fields(license_text, ROOT_LICENSE_SOURCE)
    packages: list[dict[str, Any]] = [
        {
            "SPDXID": root_id,
            "name": name,
            "versionInfo": version,
            "downloadLocation": "NOASSERTION",
            "filesAnalyzed": False,
            "licenseConcluded": root_concluded,
            "licenseDeclared": root_declared,
            "copyrightText": copyright_text,
            "annotations": [
                {
                    "annotationDate": created,
                    "annotationType": "OTHER",
                    "annotator": "Tool: gpridge-sbom",
                    "comment": source_tree_statement(source_digest_value, source_scope),
                },
                {
                    "annotationDate": created,
                    "annotationType": "OTHER",
                    "annotator": "Tool: gpridge-sbom",
                    "comment": provenance,
                },
            ],
        }
    ]
    top_level, edges = dependency_graph(components)
    package_ids = {
        item["name"]: f"SPDXRef-Package-{index}-{_safe_id(item['name'])}"
        for index, item in enumerate(components)
    }
    files: list[dict[str, Any]] = []
    file_ids: dict[str, str] = {}

    def file_id(entry: dict[str, str]) -> str:
        relative = entry["relative"]
        found = file_ids.get(relative)
        if found is None:
            found = f"SPDXRef-File-{len(file_ids)}-{_safe_id(Path(relative).name)}"
            file_ids[relative] = found
            files.append(
                {
                    "SPDXID": found,
                    "fileName": relative,
                    "checksums": [
                        *_package_checksum(entry["sha256"]),
                        {"algorithm": "SHA1", "checksumValue": entry["sha1"]},
                    ],
                    "licenseConcluded": NOASSERTION,
                    "licenseInfoInFiles": [NOASSERTION],
                    "copyrightText": NOASSERTION,
                }
            )
        return found

    def relate(source: str, kind: str, target: str) -> None:
        relationships.append(
            {
                "spdxElementId": source,
                "relationshipType": kind,
                "relatedSpdxElement": target,
            }
        )

    relationships: list[dict[str, str]] = []
    relate("SPDXRef-DOCUMENT", "DESCRIBES", root_id)
    for item in top_level:
        relate(root_id, "DEPENDS_ON", package_ids[item])
    for item in components:
        package_id = package_ids[item["name"]]
        declared, concluded = license_fields(
            item["license"], str(item.get("license_source") or "")
        )
        package: dict[str, Any] = {
            "SPDXID": package_id,
            "name": item["name"],
            "versionInfo": item["version"],
            "downloadLocation": "NOASSERTION",
            "externalRefs": [
                {
                    "referenceCategory": "PACKAGE-MANAGER",
                    "referenceType": "purl",
                    "referenceLocator": item["purl"],
                }
            ],
            "licenseConcluded": concluded,
            "licenseDeclared": declared,
            "copyrightText": NOASSERTION,
        }
        if item.get("sha256"):
            package["checksums"] = _package_checksum(item["sha256"])
        contained = edges[item["name"]]["contains"]
        package["filesAnalyzed"] = bool(contained)
        if contained:
            package["packageVerificationCode"] = {
                "packageVerificationCodeValue": package_verification_code(contained)
            }
            package["licenseInfoFromFiles"] = [NOASSERTION]
        comments = []
        if item.get("origin"):
            comments.append(f"artifact-origin: {item['origin']}")
        if item.get("version_reason"):
            comments.append(f"version-unknown-reason: {item['version_reason']}")
        if item.get("unresolved"):
            comments.append(f"unresolved-link-names: {' '.join(item['unresolved'])}")
        if comments:
            package["comment"] = "; ".join(comments)
        packages.append(package)
        node = edges[item["name"]]
        for entry in node["contains"]:
            relate(package_id, "CONTAINS", file_id(entry))
        for other in node["packages"]:
            relate(package_id, "DEPENDS_ON", package_ids[other])
        for entry in node["files"]:
            relate(package_id, "DEPENDS_ON", file_id(entry))
    return {
        "SPDXID": "SPDXRef-DOCUMENT",
        "spdxVersion": "SPDX-2.3",
        "name": f"{name}-{version}",
        "dataLicense": "CC0-1.0",
        "documentNamespace": f"https://gpridge.org/sbom/{namespace_digest}",
        "creationInfo": {"created": created, "creators": ["Tool: gpridge-sbom"]},
        "packages": packages,
        "files": files,
        "relationships": relationships,
    }


def _creation_info(created: str) -> dict[str, Any]:
    return {
        "type": "CreationInfo",
        "created": created,
        "createdBy": [TOOL_ID],
        "specVersion": "3.0.1",
    }


def spdx3_document(
    name: str,
    version: str,
    license_text: str,
    components: list[dict[str, Any]],
    created: str,
    namespace_digest: str,
    source_digest_value: str,
    source_scope: str,
    *,
    provenance: str,
) -> dict[str, Any]:
    """SPDX 3.0.1 JSON-LD.

    A known license becomes one ``simplelicensing_LicenseExpression`` per
    distinct expression, linked by ``hasDeclaredLicense`` when the package
    states it and by ``hasConcludedLicense`` when it is curated. SPDX 3
    reads a missing relationship as NoAssertion, so the other one, and both
    for an unknown license, are absent.
    """
    namespace = f"https://gpridge.org/spdx/{namespace_digest}"
    creation = _creation_info(created)
    root_id = f"{namespace}#package-{_safe_id(name)}"
    license_ids: dict[str, str] = {}
    license_graph: list[dict[str, Any]] = []

    def link_license(element_id: str, expression: str, source: str, tag: str) -> None:
        declared, concluded = license_fields(expression, source)
        for relationship, value in (
            ("hasDeclaredLicense", declared),
            ("hasConcludedLicense", concluded),
        ):
            if not known_license(value):
                continue
            license_id = license_ids.get(value)
            if license_id is None:
                license_id = f"{namespace}#license-{len(license_ids)}"
                license_ids[value] = license_id
                license_graph.append(
                    {
                        "type": "simplelicensing_LicenseExpression",
                        "spdxId": license_id,
                        "creationInfo": creation,
                        "simplelicensing_licenseExpression": value,
                    }
                )
            license_graph.append(
                {
                    "type": "Relationship",
                    "spdxId": f"{namespace}#{relationship}-{tag}",
                    "creationInfo": creation,
                    "from": element_id,
                    "relationshipType": relationship,
                    "to": [license_id],
                }
            )

    link_license(root_id, license_text, ROOT_LICENSE_SOURCE, "root")
    graph: list[dict[str, Any]] = [
        {
            "type": "SpdxDocument",
            "spdxId": f"{namespace}#document",
            "name": f"{name}-{version}",
            "creationInfo": creation,
            "dataLicense": "https://spdx.org/licenses/CC0-1.0",
            "rootElement": [root_id],
        },
        {
            "type": "SoftwareAgent",
            "spdxId": TOOL_ID,
            "name": "gpridge-sbom",
            "creationInfo": creation,
        },
        {
            "type": "software_Package",
            "spdxId": root_id,
            "name": name,
            "creationInfo": creation,
            "software_packageVersion": version,
        },
        {
            "type": "Annotation",
            "spdxId": f"{namespace}#source-tree-digest",
            "creationInfo": creation,
            "annotationType": "other",
            "subject": root_id,
            "statement": source_tree_statement(source_digest_value, source_scope),
        },
        {
            "type": "Annotation",
            "spdxId": f"{namespace}#build-provenance",
            "creationInfo": creation,
            "annotationType": "other",
            "subject": root_id,
            "statement": provenance,
        },
    ]
    top_level, edges = dependency_graph(components)
    package_ids = {
        item["name"]: f"{namespace}#package-{index}-{_safe_id(item['name'])}"
        for index, item in enumerate(components)
    }
    file_ids: dict[str, str] = {}

    def file_id(entry: dict[str, str]) -> str:
        relative = entry["relative"]
        found = file_ids.get(relative)
        if found is None:
            found = f"{namespace}#file-{len(file_ids)}-{_safe_id(Path(relative).name)}"
            file_ids[relative] = found
            graph.append(
                {
                    "type": "software_File",
                    "spdxId": found,
                    "name": relative,
                    "creationInfo": creation,
                    "verifiedUsing": [
                        {
                            "type": "Hash",
                            "algorithm": "sha256",
                            "hashValue": entry["sha256"],
                        }
                    ],
                }
            )
        return found

    def relate(tag: str, source: str, kind: str, targets: list[str]) -> None:
        if targets:
            graph.append(
                {
                    "type": "Relationship",
                    "spdxId": f"{namespace}#{tag}",
                    "creationInfo": creation,
                    "from": source,
                    "relationshipType": kind,
                    "to": targets,
                }
            )

    for index, item in enumerate(components):
        package_id = package_ids[item["name"]]
        package: dict[str, Any] = {
            "type": "software_Package",
            "spdxId": package_id,
            "name": item["name"],
            "creationInfo": creation,
            **(
                {}
                if item["version"] == NOASSERTION
                else {"software_packageVersion": item["version"]}
            ),
            "software_packageUrl": item["purl"],
        }
        if item.get("version_reason"):
            package["description"] = f"No version: {item['version_reason']}"
        if item.get("sha256"):
            package["verifiedUsing"] = [
                {
                    "type": "Hash",
                    "algorithm": "sha256",
                    "hashValue": item["sha256"],
                }
            ]
        graph.append(package)
        link_license(
            package_id,
            item["license"],
            str(item.get("license_source") or ""),
            str(index),
        )
        node = edges[item["name"]]
        relate(
            f"contains-{index}",
            package_id,
            "contains",
            [file_id(entry) for entry in node["contains"]],
        )
        relate(
            f"depends-{index}",
            package_id,
            "dependsOn",
            [package_ids[other] for other in node["packages"]]
            + [file_id(entry) for entry in node["files"]],
        )
    relate("depends", root_id, "dependsOn", [package_ids[item] for item in top_level])
    graph.extend(license_graph)
    # SPDX 3 forbids an element of type SpdxDocument in `element` and in
    # `rootElement`. The document is the collection, not one of its members.
    graph[0]["element"] = [
        item["spdxId"]
        for item in graph
        if "spdxId" in item and item.get("type") != "SpdxDocument"
    ]
    return {"@context": SPDX3_CONTEXT, "@graph": graph}


def components_from_manifest(
    entries: list[dict[str, Any]],
    source_root: Path,
    build_root: Path,
    metadata: SubprojectMetadata,
    *,
    hash_files: bool = True,
) -> list[dict[str, Any]]:
    """In-tree libraries named by the build, each hashed from its own file.

    Each entry names its library, its Meson subproject (empty for this
    project), and its Cargo crate when Cargo builds it. Version and license
    come from that subproject's metadata. ``hash_files=False`` records the
    same components without requiring the built files (a source
    distribution of a configured tree).
    """
    components: list[dict[str, Any]] = []
    for entry in sorted(entries, key=lambda item: str(item.get("name", ""))):
        name = entry.get("name")
        raw_path = entry.get("path")
        if not isinstance(name, str) or not name:
            continue
        subproject = str(entry.get("subproject") or "")
        crate = str(entry.get("crate") or "") or None
        version, version_source, version_reason = metadata.library_version(
            name, subproject, crate
        )
        license_text, license_source = metadata.library_license(name, subproject, crate)
        component: dict[str, Any] = {
            "name": name,
            "version": version,
            "purl": purl(name, version),
            "license": license_text,
            "files": [],
            "header_only": False,
            "origin": "in-tree",
            "subproject": subproject,
        }
        if version_source:
            component["version_source"] = version_source
        if version_reason:
            component["version_reason"] = version_reason
        if license_source:
            component["license_source"] = license_source
        if hash_files:
            if not isinstance(raw_path, str) or not raw_path:
                raise InTreeArtifactMissing(
                    f"in-tree SBOM artifact for {name} is missing: no path. "
                    "Refusing to hash a system library or to omit the hash."
                )
            path = Path(raw_path)
            if not path.is_file():
                raise InTreeArtifactMissing(
                    f"in-tree SBOM artifact for {name} is missing: {path}. "
                    "Refusing to hash a system library or to omit the hash."
                )
            entry = file_entry(path.resolve(), source_root, build_root)
            component["files"] = [entry]
            component["artifact"] = entry["path"]
            component["sha256"] = entry["sha256"]
        components.append(component)
    return components


def replace_component(
    by_name: dict[str, dict[str, Any]], replacement: dict[str, Any]
) -> None:
    """Put ``replacement`` in ``by_name``, keeping the replaced link edges.

    The replacement's own artifact identifies it. The libraries the
    replaced Meson dependency links, its files after the first, and the
    link names it could not resolve stay on the component.
    """
    key = replacement["name"].lower()
    replaced = by_name.get(key)
    by_name[key] = replacement
    if replaced is None:
        return
    linked = [
        entry
        for entry in replaced["files"][1:]
        if entry["relative"] not in {own["relative"] for own in replacement["files"]}
    ]
    if linked and not replacement["files"]:
        raise InTreeArtifactMissing(
            f"{replacement['name']} has no artifact of its own to carry the "
            f"libraries {replaced['name']} links"
        )
    replacement["files"] = replacement["files"] + linked
    unresolved = list(replacement.get("unresolved", []))
    unresolved += [
        name for name in replaced.get("unresolved", []) if name not in unresolved
    ]
    if unresolved:
        replacement["unresolved"] = unresolved


def _tree_sha256(root: Path) -> str:
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise InTreeArtifactMissing(f"python-resolved header tree is empty: {root}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _robin_map_version(robin_dir: Path) -> tuple[str, str, str]:
    header = robin_dir / "tsl" / "robin_growth_policy.h"
    if not header.is_file():
        return (
            NOASSERTION,
            "",
            f"{robin_dir.name}/tsl/robin_growth_policy.h is missing",
        )
    text = header.read_text(encoding="utf-8", errors="replace")
    parts: list[str] = []
    for macro in (
        "TSL_RH_VERSION_MAJOR",
        "TSL_RH_VERSION_MINOR",
        "TSL_RH_VERSION_PATCH",
    ):
        match = re.search(rf"^\s*#\s*define\s+{macro}\s+(\d+)\b", text, re.M)
        if not match:
            return (
                NOASSERTION,
                "",
                f"{header.name} does not define {macro}",
            )
        parts.append(match.group(1))
    return ".".join(parts), "vendored-source", ""


def _robin_map_license(robin_dir: Path) -> tuple[str, str]:
    for relative in (
        "tsl/robin_map.h",
        "tsl/robin_growth_policy.h",
        "tsl/robin_hash.h",
    ):
        path = robin_dir / relative
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")[:1500]
        spdx = _spdx_expression(text)
        if spdx:
            return spdx, "spdx-header"
        if "MIT License" in text:
            return "MIT", "license-header"
    return dependency_license({"name": "robin-map"}), "curated"


def _nanobind_license(version: str, source: Path) -> tuple[str, str]:
    site_packages = source.parent.parent.parent
    candidates = [
        site_packages / f"nanobind-{version}.dist-info" / "licenses" / "LICENSE",
        site_packages / f"nanobind-{version}.dist-info" / "LICENSE",
        source.parent.parent / "LICENSE",
    ]
    for candidate in candidates:
        if not candidate.is_file():
            continue
        text = candidate.read_text(encoding="utf-8", errors="replace")
        if (
            "Redistribution and use in source and binary forms" in text
            and "Neither the name of the" in text
        ):
            return "BSD-3-Clause", "license-file"
    return dependency_license({"name": "nanobind"}), "curated"


def python_components(
    data: dict[str, Any],
    source_root: Path,
    build_root: Path,
    *,
    hash_files: bool = True,
) -> list[dict[str, Any]]:
    """Python-resolved binding dependencies (nanobind and vendored robin-map)."""
    nb = data.get("nanobind")
    if not isinstance(nb, dict):
        return []
    components: list[dict[str, Any]] = []
    version = str(nb.get("version") or "").strip()
    if version.lower() in UNKNOWN_VERSIONS:
        version = NOASSERTION
    raw_source = str(nb.get("source") or "")
    raw_robin = str(nb.get("robin") or "")
    header_sha = str(nb.get("header_sha256") or "")
    source = Path(raw_source) if raw_source else None
    files: list[dict[str, str]] = []
    if hash_files:
        if source is None or not source.is_file():
            raise InTreeArtifactMissing(
                f"python-resolved SBOM artifact for nanobind is missing: {raw_source or 'no path'}"
            )
        files = [file_entry(source.resolve(), source_root, build_root)]
    nb_license, nb_license_source = (
        _nanobind_license(version, source)
        if source is not None
        else (dependency_license({"name": "nanobind"}), "curated")
    )
    nb_component: dict[str, Any] = {
        "name": "nanobind",
        "version": version,
        "purl": purl("nanobind", version),
        "license": nb_license,
        "license_source": nb_license_source,
        "version_source": "python-package" if version != NOASSERTION else "",
        "files": files,
        "header_only": False,
        "origin": "system",
    }
    if not nb_component["version_source"]:
        nb_component.pop("version_source")
    if files:
        nb_component["artifact"] = files[0]["path"]
        nb_component["sha256"] = files[0]["sha256"]
    if hash_files and header_sha:
        nb_component["header_sha256"] = header_sha
    components.append(nb_component)

    if raw_robin:
        robin_dir = Path(raw_robin)
        if hash_files and not robin_dir.is_dir():
            raise InTreeArtifactMissing(
                f"python-resolved SBOM artifact for robin-map is missing: {raw_robin}"
            )
        if robin_dir.is_dir():
            rm_version, rm_version_source, rm_version_reason = _robin_map_version(
                robin_dir
            )
            rm_license, rm_license_source = _robin_map_license(robin_dir)
            rm_header_sha = _tree_sha256(robin_dir) if hash_files else ""
        else:
            rm_version, rm_version_source, rm_version_reason = (
                NOASSERTION,
                "",
                "robin-map include directory is missing: "
                + scrub(raw_robin, source_root, build_root),
            )
            rm_license, rm_license_source = (
                dependency_license({"name": "robin-map"}),
                "curated",
            )
            rm_header_sha = ""
        rm_component: dict[str, Any] = {
            "name": "robin-map",
            "version": rm_version,
            "purl": purl("robin-map", rm_version),
            "license": rm_license,
            "license_source": rm_license_source,
            "files": [],
            "header_only": True,
            "origin": "system",
            "parent": "nanobind",
        }
        if rm_version_source:
            rm_component["version_source"] = rm_version_source
        if rm_version_reason:
            rm_component["version_reason"] = rm_version_reason
        if rm_header_sha:
            rm_component["header_sha256"] = rm_header_sha
        components.append(rm_component)
    return components


def target_outputs(records: list[dict[str, Any]]) -> dict[str, list[Path]]:
    outputs: dict[str, list[Path]] = {}
    for record in records:
        if not isinstance(record, dict):
            continue
        ident = record.get("id")
        filenames = record.get("filename")
        if not isinstance(ident, str) or not isinstance(filenames, list):
            continue
        outputs[ident] = [Path(item) for item in filenames if isinstance(item, str)]
    return outputs


def depfile_escape(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace(" ", "\\ ")


def write_depfile(path: Path, target: Path, dependencies: list[Path]) -> None:
    unique = sorted(
        {item.resolve() for item in dependencies if item.is_file()},
        key=lambda item: str(item),
    )
    body = f"{depfile_escape(target)}: " + " ".join(
        depfile_escape(item) for item in unique
    )
    path.write_text(body + "\n", encoding="utf-8")


def git_head_files(root: Path) -> list[Path]:
    """``HEAD`` and the branch ref it names, for a git source root.

    The document records the commit, so a new commit or a checkout has to
    rerun the generator even when no tracked file changes.
    """
    if not _own_git_root(root):
        return []
    files = [_git_path(root, "HEAD")]
    symbolic = subprocess.run(
        ["git", "-C", str(root), "symbolic-ref", "--quiet", "HEAD"],
        capture_output=True,
        check=False,
        text=True,
    )
    if symbolic.returncode == 0 and symbolic.stdout.strip():
        files.append(_git_path(root, symbolic.stdout.strip()))
    return files


def _git_path(root: Path, name: str) -> Path:
    resolved = _git(root, ["rev-parse", "--git-path", name])
    assert isinstance(resolved, str)
    path = Path(resolved.strip())
    return path if path.is_absolute() else root / path


def write_if_changed(path: Path, data: bytes) -> None:
    """Write generated output only when its bytes changed.

    The digest header is an input to the main library. Preserving its mtime on
    a no-op SBOM generation prevents a transitive relink of every consumer.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == data:
        return
    path.write_bytes(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--meson-info", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument(
        "--license",
        help="the root's SPDX expression; default: the project() license "
        "in intro-projectinfo.json",
    )
    parser.add_argument("--cdx", type=Path, required=True)
    parser.add_argument("--spdx", type=Path, required=True)
    parser.add_argument("--spdx3", type=Path, required=True)
    parser.add_argument("--sha", type=Path, required=True)
    parser.add_argument("--header", type=Path, required=True)
    parser.add_argument("--depfile", type=Path)
    parser.add_argument("--in-tree-manifest", type=Path)
    parser.add_argument("--python-components", type=Path)
    parser.add_argument(
        "--source-distribution",
        action="store_true",
        help="record dependency metadata without host-compiled artifact hashes",
    )
    args = parser.parse_args()

    root = args.source_root.resolve()
    build_root = args.meson_info.resolve().parent
    dependencies = read_json(args.meson_info, "intro-dependencies.json", [])
    target_records = read_json(args.meson_info, "intro-targets.json", [])
    targets = target_outputs(target_records)
    manifest = (
        json.loads(args.in_tree_manifest.read_text(encoding="utf-8"))
        if args.in_tree_manifest is not None
        else []
    )
    if not isinstance(manifest, list):
        raise SystemExit("--in-tree-manifest must be a JSON list")
    python_manifest = (
        json.loads(args.python_components.read_text(encoding="utf-8"))
        if args.python_components is not None
        else {}
    )
    if not isinstance(python_manifest, dict):
        raise SystemExit("--python-components must be a JSON object")
    project = read_json(args.meson_info, "intro-projectinfo.json", {})
    root_license = (
        args.license
        if args.license is not None
        else _normalise_license(project.get("license"))
    )
    if root_license is None:
        raise SystemExit(
            "no root license: pass --license or declare license: in project()"
        )
    options, withheld_options = published_build_options(
        read_json(args.meson_info, "intro-buildoptions.json", []),
        root,
        build_root,
    )
    raw_compilers = read_json(args.meson_info, "intro-compilers.json", {})
    compilers = scrub(raw_compilers, root, build_root)
    hash_files = not args.source_distribution
    search_source = "explicit-only"

    @cache
    def library_search_dirs() -> tuple[str, ...]:
        nonlocal search_source
        toolchain_dirs = compiler_search_directories(raw_compilers)
        search_source = "compiler" if toolchain_dirs is not None else "default-list"
        return SYSTEM_LIBRARY_DIRECTORIES if toolchain_dirs is None else toolchain_dirs

    metadata = SubprojectMetadata(root, project)
    try:
        components = collect_components(
            dependencies,
            root,
            build_root,
            library_search_dirs,
            targets=targets,
            hash_files=hash_files,
            openmp=openmp_runtime(raw_compilers),
            libc=libc_release(raw_compilers),
        )
        by_name = {item["name"].lower(): item for item in components}
        for extra in components_from_manifest(
            manifest, root, build_root, metadata, hash_files=hash_files
        ):
            replace_component(by_name, extra)
        for extra in python_components(
            python_manifest, root, build_root, hash_files=hash_files
        ):
            replace_component(by_name, extra)
        components = [by_name[name] for name in sorted(by_name)]
        components.extend(static_components(metadata, components))
        components.extend(subproject_components(metadata, components, target_records))
        components.sort(key=lambda item: item["name"].lower())
        if root_license != NOASSERTION:
            checked_license(
                root_license,
                "--license"
                if args.license is not None
                else "the project() license in intro-projectinfo.json",
            )
        for item in components:
            if item["license"] != NOASSERTION:
                checked_license(
                    item["license"],
                    f"component {item['name']} "
                    f"({item.get('license_source') or 'no license source'})",
                )
    except (InTreeArtifactMissing, InvalidLicenseExpression) as exc:
        raise SystemExit(str(exc)) from exc
    source_digest_value, source_scope = source_digest(root)
    commit, dirty = git_provenance(root, args.version)
    properties = [
        {"name": "gpridge:git-commit", "value": commit},
        {"name": "gpridge:git-dirty", "value": dirty},
        {"name": "gpridge:source-digest-scope", "value": source_scope},
        {"name": SOURCE_TREE_PROPERTY, "value": source_digest_value},
        {
            "name": "gpridge:meson-project-version",
            "value": str(project.get("version", args.version)),
        },
        {
            "name": "gpridge:compilers",
            "value": json.dumps(compilers, sort_keys=True, separators=(",", ":")),
        },
        {
            "name": "gpridge:build-options",
            "value": json.dumps(options, sort_keys=True, separators=(",", ":")),
        },
        {
            "name": "gpridge:build-options-withheld",
            "value": json.dumps(withheld_options, separators=(",", ":")),
        },
        {
            "name": "gpridge:inventory",
            "value": "source-distribution" if args.source_distribution else "build",
        },
    ]
    if hash_files:
        properties.append(
            {"name": "gpridge:library-search-directories", "value": search_source}
        )
    cdx_document = cyclonedx_document(
        args.name,
        args.version,
        root_license,
        components,
        properties,
        source_digest_value,
    )
    cdx = canonical(cdx_document)
    digest = hashlib.sha256(cdx).hexdigest()
    epoch, created = source_epoch()
    spdx = content_addressed(
        lambda namespace: spdx2_document(
            args.name,
            args.version,
            root_license,
            components,
            created,
            namespace,
            source_digest_value,
            source_scope,
            copyright_text=license_file_copyright(root),
            provenance=provenance_statement(properties),
        ),
        digest,
    )
    spdx3 = content_addressed(
        lambda namespace: spdx3_document(
            args.name,
            args.version,
            root_license,
            components,
            created,
            namespace,
            source_digest_value,
            source_scope,
            provenance=provenance_statement(properties),
        ),
        digest,
    )
    for path, data in ((args.cdx, cdx), (args.spdx, spdx), (args.spdx3, spdx3)):
        write_if_changed(path, data)
    write_if_changed(args.sha, (digest + "\n").encode())
    write_if_changed(
        args.header,
        (
            "#ifndef GPR_SBOM_DIGEST_H\n#define GPR_SBOM_DIGEST_H\n"
            f'#define GPR_SBOM_SHA256 "{digest}"\n'
            f'#define GPR_SOURCE_DATE_EPOCH "{epoch}"\n'
            "#endif\n"
        ).encode(),
    )
    if args.depfile is not None:
        deps = [
            root / "meson.build",
            root / "meson_options.txt",
            root / "pyproject.toml",
            *tracked_source_files(root),
            *git_head_files(root),
            *args.meson_info.glob("intro-*.json"),
            *(
                []
                if args.source_distribution
                else [
                    path
                    for dependency in dependencies
                    for path in _artifact_candidates(
                        dependency,
                        library_search_dirs,
                        build_root=build_root,
                        targets=targets,
                        openmp=openmp_runtime(raw_compilers),
                    )
                ]
            ),
            *([args.in_tree_manifest] if args.in_tree_manifest is not None else []),
            *([args.python_components] if args.python_components is not None else []),
            *(
                Path(entry["path"])
                for entry in manifest
                if isinstance(entry, dict) and isinstance(entry.get("path"), str)
            ),
            *(
                []
                if args.source_distribution
                or not isinstance(python_manifest.get("nanobind"), dict)
                else [
                    *(
                        [Path(python_manifest["nanobind"]["source"])]
                        if isinstance(python_manifest["nanobind"].get("source"), str)
                        else []
                    ),
                    *(
                        sorted(Path(python_manifest["nanobind"]["include"]).rglob("*"))
                        if isinstance(python_manifest["nanobind"].get("include"), str)
                        and Path(python_manifest["nanobind"]["include"]).is_dir()
                        else []
                    ),
                    *(
                        sorted(Path(python_manifest["nanobind"]["robin"]).rglob("*"))
                        if isinstance(python_manifest["nanobind"].get("robin"), str)
                        and Path(python_manifest["nanobind"]["robin"]).is_dir()
                        else []
                    ),
                ]
            ),
        ]
        write_depfile(args.depfile, args.cdx, deps)


if __name__ == "__main__":
    main()
