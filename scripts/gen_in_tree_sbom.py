#!/usr/bin/env python3
"""Generate deterministic CycloneDX and SPDX build SBOMs from Meson data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tomllib
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
    "ira": "GPL-3.0-or-later AND Apache-2.0",
    "tomlplusplus": "MIT",
    "rgsaddle-headers": "MIT",
    "gpulite": "MIT",
    "eindir-core": "MIT",
    "rgsaddle": "MIT",
    "dlpk": "Apache-2.0",
}
_STATIC_COMPONENT_METADATA = (
    ("ira", "ira", ("ira",)),
    ("tomlplusplus", "tomlplusplus", ("tomlplusplus",)),
    ("rgsaddle-headers", "rgsaddle-headers", ("rgsaddle-headers", "rgpot")),
    ("gpulite", "gpulite", ("gpulite", "linkcell")),
    ("Eigen3", "eigen", ("eigen", "eigen3")),
    ("eindir-core", "eindir-core", ("anneal-core",)),
    ("rgsaddle", "rgsaddle", ("anneal-core",)),
    ("dlpk", "dlpk", ("anneal-core",)),
)


def dependency_license(dependency: dict[str, Any]) -> str:
    """Return a declared package license, falling back to project metadata."""
    for key in ("license", "license_expression", "licenseExpression"):
        value = dependency.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    name = dependency.get("name")
    if isinstance(name, str):
        known = _KNOWN_LICENSES.get(name.rsplit("::", 1)[-1].lower())
        if known is not None:
            return known
    return "NOASSERTION"


def canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def read_json(directory: Path, name: str, default: Any) -> Any:
    path = directory / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def source_epoch() -> tuple[str, str]:
    value = os.environ.get("SOURCE_DATE_EPOCH", "").strip() or "0"
    if value.startswith("-") or not value.isdigit():
        raise SystemExit(f"SOURCE_DATE_EPOCH is not a non-negative integer: {value}")
    timestamp = datetime.fromtimestamp(int(value), UTC)
    return value, timestamp.isoformat(timespec="seconds").replace("+00:00", "Z")


def _replace_path(value: str, path: Path, replacement: str) -> str:
    variants = {str(path), str(path.resolve())}
    for variant in sorted(variants, key=len, reverse=True):
        if variant in {"", "/"}:
            continue
        value = re.sub(
            rf"(?<![^/\\]){re.escape(variant)}(?=$|[/\\])",
            replacement,
            value,
        )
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


def scrub(value: Any, source_root: Path, build_root: Path) -> Any:
    """Remove this build's roots and exact user path segments."""
    if isinstance(value, str):
        result = _replace_path(value, build_root, "/build")
        result = _replace_path(result, source_root, "/source")
        home = _home_path()
        if home is not None:
            result = _replace_path(result, home, "/home/<user>")
        usernames = sorted(
            {
                item
                for item in (os.environ.get("USER"), os.environ.get("USERNAME"))
                if item
            }
        )
        for username in usernames:
            result = re.sub(
                rf"(?:(?<=/)|(?<=\\)){re.escape(username)}(?=(?:/|\\|$))",
                "<user>",
                result,
            )
        return result
    if isinstance(value, list):
        return [scrub(item, source_root, build_root) for item in value]
    if isinstance(value, dict):
        return {
            key: scrub(item, source_root, build_root) for key, item in value.items()
        }
    return value


def _git(root: Path, args: list[str], *, binary: bool = False) -> str | bytes | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            check=True,
            capture_output=True,
            text=not binary,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, OSError):
        return None
    return completed.stdout


def _own_git_root(root: Path) -> bool:
    """True when ``root`` is a git work tree, not a directory inside another one."""
    toplevel = _git(root, ["rev-parse", "--show-toplevel"])
    if not isinstance(toplevel, str):
        return False
    try:
        return Path(toplevel.strip()).resolve() == root.resolve()
    except OSError:
        return False


def git_provenance(root: Path, fallback: str) -> tuple[str, str]:
    """Return ``(commit, dirty)`` for this source root.

    ``dirty`` is ``"true"`` when a tracked file differs from HEAD. A directory
    nested in some other repository does not inherit that repository's HEAD.
    """
    if not _own_git_root(root):
        return fallback, "false"
    commit = _git(root, ["rev-parse", "HEAD"])
    if not isinstance(commit, str) or not commit.strip():
        return fallback, "false"
    status = _git(root, ["status", "--porcelain", "--untracked-files=no"])
    if not isinstance(status, str):
        return commit.strip(), "false"
    return commit.strip(), "true" if status.strip() else "false"


def _tracked_entries(root: Path) -> list[tuple[str, str, str]]:
    """Tracked ``(path, mode, object)`` rows for this source root, path-sorted."""
    if not _own_git_root(root):
        return []
    listed = _git(root, ["ls-files", "-s", "-z"], binary=True)
    if not isinstance(listed, bytes):
        return []
    entries: list[tuple[str, str, str]] = []
    for item in listed.split(b"\0"):
        if not item or b"\t" not in item:
            continue
        meta, path = item.split(b"\t", 1)
        parts = meta.split()
        if len(parts) < 3:
            continue
        try:
            rel = path.decode()
        except UnicodeDecodeError:
            rel = path.decode("utf-8", "surrogateescape")
        entries.append((rel, parts[0].decode(), parts[1].decode()))
    entries.sort(key=lambda row: row[0].encode())
    return entries


def source_digest(root: Path) -> tuple[str, str]:
    """SHA-256 of the tracked work tree, or of ``meson.build`` outside git.

    The second value is the scope name recorded on the document:
    ``tracked-tree`` or ``meson-build``.
    """
    entries = _tracked_entries(root)
    if not entries:
        meson_build = root / "meson.build"
        return hashlib.sha256(meson_build.read_bytes()).hexdigest(), "meson-build"
    hasher = hashlib.sha256()
    for rel, mode, obj in entries:
        hasher.update(rel.encode())
        hasher.update(b"\0")
        file_path = root / rel
        if mode == "160000":
            hasher.update(obj.encode())
        elif file_path.is_symlink():
            hasher.update(os.readlink(file_path).encode())
        elif file_path.is_file():
            hasher.update(file_path.read_bytes())
        hasher.update(b"\0")
    return hasher.hexdigest(), "tracked-tree"


def tracked_source_files(root: Path) -> list[Path]:
    entries = _tracked_entries(root)
    if not entries:
        return [root / "meson.build"]
    return [root / rel for rel, _mode, _obj in entries]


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
    directories: list[Path] = []
    seen: set[str] = set()
    for token in tokens:
        if token.startswith("-L") and len(token) > 2:
            directories.append(Path(token[2:]))
    directories.extend(Path(item) for item in system_dirs)
    unique: list[Path] = []
    for directory in directories:
        key = str(directory)
        if key not in seen:
            seen.add(key)
            unique.append(directory)
    return unique


def _find_in_directories(name: str, directories: list[Path]) -> Path | None:
    """The library the linker would open for ``-lname`` in these directories."""
    for directory in directories:
        if not directory.is_dir():
            continue
        shared = directory / f"lib{name}.so"
        if shared.is_file():
            return shared.resolve()
        dylib = directory / f"lib{name}.dylib"
        if dylib.is_file():
            return dylib.resolve()
        versioned = sorted(
            (
                path
                for path in directory.glob(f"lib{name}.so.*")
                if path.is_file() and _library_id(path) == name
            ),
            key=lambda path: path.name,
        )
        if versioned:
            return versioned[0].resolve()
        static = directory / f"lib{name}.a"
        if static.is_file():
            return static.resolve()
    return None


def resolve_libraries(
    dependency: dict[str, Any],
    system_dirs: tuple[str, ...] = SYSTEM_LIBRARY_DIRECTORIES,
) -> list[Path]:
    """Resolved libraries in link-argument order, one file per ``-l`` name."""
    tokens = _iter_link_tokens(dependency)
    directories = _search_directories(tokens, system_dirs)
    resolved: list[Path] = []
    seen: set[Path] = set()

    def add(path: Path) -> None:
        try:
            resolved_path = path.resolve()
        except OSError:
            return
        if (
            resolved_path.is_file()
            and _library_id(resolved_path)
            and resolved_path not in seen
        ):
            seen.add(resolved_path)
            resolved.append(resolved_path)

    for token in tokens:
        if token.startswith("-l") and not token.startswith("-L") and len(token) > 2:
            found = _find_in_directories(token[2:], directories)
            if found is not None:
                add(found)
        elif token == "-fopenmp":
            for name in ("gomp", "omp"):
                found = _find_in_directories(name, directories)
                if found is not None:
                    add(found)
                    break
        else:
            candidate = Path(token)
            if candidate.is_absolute():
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
    system_dirs: tuple[str, ...] = SYSTEM_LIBRARY_DIRECTORIES,
    build_root: Path | None = None,
    targets: dict[str, list[Path]] | None = None,
) -> list[Path]:
    if dependency_is_in_tree(dependency, build_root):
        return in_tree_libraries(dependency, build_root, targets)
    return resolve_libraries(dependency, system_dirs)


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


def _safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9.-]+", "-", value).strip("-.")
    return cleaned or "component"


def collect_components(
    dependencies: list[dict[str, Any]],
    source_root: Path,
    build_root: Path,
    system_dirs: tuple[str, ...] = SYSTEM_LIBRARY_DIRECTORIES,
    targets: dict[str, list[Path]] | None = None,
) -> list[dict[str, Any]]:
    components: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    ordered_deps = sorted(
        (item for item in dependencies if isinstance(item, dict)),
        key=lambda item: str(item.get("name", "")),
    )
    for dependency in ordered_deps:
        name = dependency.get("name")
        version = dependency.get("version")
        if not isinstance(name, str) or not name:
            continue
        if not isinstance(version, str) or not version or version.lower() == "unknown":
            continue
        key = (name.lower(), version)
        if key in seen:
            continue
        seen.add(key)
        in_tree = dependency_is_in_tree(dependency, build_root)
        if in_tree:
            libraries = in_tree_libraries(dependency, build_root, targets)
        else:
            libraries = resolve_libraries(dependency, system_dirs)
        primary = primary_library(dependency, libraries)
        ordered = [primary] if primary is not None else []
        ordered.extend(path for path in libraries if path != primary)
        files: list[dict[str, str]] = []
        for path in ordered:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            scrubbed = scrub(str(path), source_root, build_root)
            files.append(
                {
                    "path": str(scrubbed),
                    "relative": relative_filename(str(scrubbed)),
                    "sha256": digest,
                }
            )
        component: dict[str, Any] = {
            "name": name,
            "version": version,
            "purl": f"pkg:generic/{name}@{version}",
            "license": dependency_license(dependency),
            "files": files,
            "header_only": not files and not _has_library_link(dependency),
        }
        if files and in_tree:
            component["origin"] = "in-tree"
        elif files:
            component["origin"] = "system"
        if files:
            component["artifact"] = files[0]["path"]
            component["sha256"] = files[0]["sha256"]
        components.append(component)
    return components


def collect_source_components(
    dependencies: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Dependency metadata for a source distribution, without host artifacts."""
    components: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for dependency in sorted(
        (item for item in dependencies if isinstance(item, dict)),
        key=lambda item: str(item.get("name", "")).lower(),
    ):
        name = dependency.get("name")
        version = dependency.get("version")
        if not isinstance(name, str) or not name:
            continue
        if not isinstance(version, str) or not version:
            continue
        key = (name.lower(), version)
        if key in seen:
            continue
        seen.add(key)
        components.append(
            {
                "name": name,
                "version": version,
                "purl": f"pkg:generic/{name}@{version}",
                "license": dependency_license(dependency),
                "files": [],
                "header_only": not _has_library_link(dependency),
            }
        )
    return components


def _meson_project_metadata(path: Path) -> tuple[str, str] | None:
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    version = re.search(r"\bversion\s*:\s*['\"]([^'\"]+)['\"]", text)
    license_match = re.search(r"\blicense\s*:\s*['\"]([^'\"]+)['\"]", text)
    if version is None:
        return None
    return version.group(1), license_match.group(1) if license_match else ""


def _cargo_package_metadata(root: Path, package: str) -> tuple[str, str] | None:
    version = ""
    for lock in (root / package / "Cargo.lock", root / "anneal" / "Cargo.lock"):
        try:
            data = tomllib.loads(lock.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            continue
        for item in data.get("package", []):
            if item.get("name") == package and isinstance(item.get("version"), str):
                version = item["version"]
                break
        if version:
            break
    if not version:
        return None
    license_text = ""
    for manifest in (
        root / package / "Cargo.toml",
        root / "anneal" / "Cargo.toml",
    ):
        try:
            data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError):
            continue
        metadata = data.get("package", {})
        if metadata.get("name") == package:
            declared = metadata.get("license")
            if isinstance(declared, str):
                license_text = declared
            break
    return version, license_text


def _static_component_metadata(
    source_root: Path, directory: str, package: str
) -> tuple[str, str] | None:
    subprojects = source_root / "subprojects"
    for meson_file in (
        subprojects / directory / "meson.build",
        subprojects / "packagefiles" / directory / "meson.build",
    ):
        metadata = _meson_project_metadata(meson_file)
        if metadata is not None:
            return metadata
    return _cargo_package_metadata(subprojects, package)


def static_components(
    source_root: Path,
    existing: list[dict[str, Any]],
    dependencies: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Inventory vendored components from their checked-out build metadata."""
    if not (source_root / "subprojects").is_dir():
        return []
    names = {str(item["name"]).lower() for item in existing}
    active = set(names)
    active.update(
        str(item.get("name", "")).lower()
        for item in dependencies or []
        if isinstance(item, dict)
    )
    header_only = {"eigen3", "gpulite", "rgsaddle-headers", "tomlplusplus"}
    components: list[dict[str, Any]] = []
    for name, metadata_name, parents in _STATIC_COMPONENT_METADATA:
        if name.lower() in names:
            continue
        if not active.intersection(parents):
            continue
        metadata = _static_component_metadata(source_root, metadata_name, metadata_name)
        if metadata is None:
            continue
        version, declared_license = metadata
        components.append(
            {
                "name": name,
                "version": version,
                "purl": f"pkg:generic/{name}@{version}",
                "license": dependency_license(
                    {"name": name, "license": declared_license}
                ),
                "files": [],
                "header_only": name.lower() in header_only,
                "origin": "in-tree",
            }
        )
    return components


def _cyclonedx_component(item: dict[str, Any]) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "bom-ref": item["purl"],
        "type": "library",
        "name": item["name"],
        "version": item["version"],
        "purl": item["purl"],
    }
    if item.get("sha256"):
        payload["hashes"] = [{"alg": "SHA-256", "content": item["sha256"]}]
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
    if item.get("version_reason"):
        properties.append(
            {
                "name": "gpridge:version-unknown-reason",
                "value": str(item["version_reason"]),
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
    if properties:
        payload["properties"] = properties
    return payload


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
                "licenses": [{"expression": license_text}],
                "hashes": [{"alg": "SHA-256", "content": source_digest_value}],
                "properties": properties,
            }
        },
        "components": [_cyclonedx_component(item) for item in components],
        "dependencies": [
            {
                "ref": f"pkg:generic/{name}@{version}",
                "dependsOn": [item["purl"] for item in components],
            }
        ],
    }


def _package_checksum(digest: str) -> list[dict[str, str]]:
    return [{"algorithm": "SHA256", "checksumValue": digest}]


def spdx2_document(
    name: str,
    version: str,
    license_text: str,
    components: list[dict[str, Any]],
    created: str,
    namespace_digest: str,
    source_digest_value: str,
) -> dict[str, Any]:
    root_id = f"SPDXRef-Package-{_safe_id(name)}"
    packages: list[dict[str, Any]] = [
        {
            "SPDXID": root_id,
            "name": name,
            "versionInfo": version,
            "downloadLocation": "NOASSERTION",
            "licenseConcluded": license_text,
            "licenseDeclared": license_text,
            "checksums": _package_checksum(source_digest_value),
        }
    ]
    files: list[dict[str, Any]] = []
    file_ids: dict[str, str] = {}
    relationships = [
        {
            "spdxElementId": "SPDXRef-DOCUMENT",
            "relationshipType": "DESCRIBES",
            "relatedSpdxElement": root_id,
        }
    ]
    for index, item in enumerate(components):
        package_id = f"SPDXRef-Package-{index}-{_safe_id(item['name'])}"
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
            "licenseConcluded": item["license"],
            "licenseDeclared": item["license"],
        }
        if item.get("sha256"):
            package["checksums"] = _package_checksum(item["sha256"])
        comments = []
        if item.get("origin"):
            comments.append(f"artifact-origin: {item['origin']}")
        if item.get("version_reason"):
            comments.append(f"version-unknown-reason: {item['version_reason']}")
        if comments:
            package["comment"] = "; ".join(comments)
        packages.append(package)
        relationships.append(
            {
                "spdxElementId": root_id,
                "relationshipType": "DEPENDS_ON",
                "relatedSpdxElement": package_id,
            }
        )
        for entry in item["files"]:
            relative = entry["relative"]
            file_id = file_ids.get(relative)
            if file_id is None:
                file_id = f"SPDXRef-File-{len(file_ids)}-{_safe_id(item['name'])}"
                file_ids[relative] = file_id
                files.append(
                    {
                        "SPDXID": file_id,
                        "fileName": relative,
                        "checksums": _package_checksum(entry["sha256"]),
                    }
                )
            relationships.append(
                {
                    "spdxElementId": package_id,
                    "relationshipType": "CONTAINS",
                    "relatedSpdxElement": file_id,
                }
            )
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
    components: list[dict[str, Any]],
    created: str,
    namespace_digest: str,
    source_digest_value: str,
) -> dict[str, Any]:
    namespace = f"https://gpridge.org/spdx/{namespace_digest}"
    creation = _creation_info(created)
    root_id = f"{namespace}#package-{_safe_id(name)}"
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
            "verifiedUsing": [
                {
                    "type": "Hash",
                    "algorithm": "sha256",
                    "hashValue": source_digest_value,
                }
            ],
        },
    ]
    package_ids: list[str] = []
    file_ids: dict[str, str] = {}
    for index, item in enumerate(components):
        package_id = f"{namespace}#package-{index}-{_safe_id(item['name'])}"
        package_ids.append(package_id)
        package: dict[str, Any] = {
            "type": "software_Package",
            "spdxId": package_id,
            "name": item["name"],
            "creationInfo": creation,
            "software_packageVersion": item["version"],
            "software_packageUrl": item["purl"],
        }
        if item.get("version_reason"):
            package["description"] = (
                f"Version unknown: {item['version_reason']}"
            )
        if item.get("sha256"):
            package["verifiedUsing"] = [
                {
                    "type": "Hash",
                    "algorithm": "sha256",
                    "hashValue": item["sha256"],
                }
            ]
        graph.append(package)
        contained: list[str] = []
        for entry in item["files"]:
            relative = entry["relative"]
            file_id = file_ids.get(relative)
            if file_id is None:
                file_id = f"{namespace}#file-{len(file_ids)}-{_safe_id(item['name'])}"
                file_ids[relative] = file_id
                graph.append(
                    {
                        "type": "software_File",
                        "spdxId": file_id,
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
            contained.append(file_id)
        if contained:
            graph.append(
                {
                    "type": "Relationship",
                    "spdxId": f"{namespace}#contains-{index}",
                    "creationInfo": creation,
                    "from": package_id,
                    "relationshipType": "contains",
                    "to": contained,
                }
            )
    if package_ids:
        graph.append(
            {
                "type": "Relationship",
                "spdxId": f"{namespace}#depends",
                "creationInfo": creation,
                "from": root_id,
                "relationshipType": "dependsOn",
                "to": package_ids,
            }
        )
    graph[0]["element"] = [item["spdxId"] for item in graph if "spdxId" in item]
    return {"@context": SPDX3_CONTEXT, "@graph": graph}


def components_from_manifest(
    entries: list[dict[str, Any]],
    source_root: Path,
    build_root: Path,
) -> list[dict[str, Any]]:
    """In-tree libraries named by the build, each hashed from its own file."""
    components: list[dict[str, Any]] = []
    for entry in sorted(entries, key=lambda item: str(item.get("name", ""))):
        name = entry.get("name")
        version = entry.get("version")
        version_reason = entry.get("version_reason")
        raw_path = entry.get("path")
        if not isinstance(name, str) or not name:
            continue
        if not isinstance(version, str) or not version:
            raise InTreeArtifactMissing(
                f"in-tree SBOM artifact for {name} has no version. "
                "Refusing to hash a system library or to omit the hash."
            )
        if version.lower() == "unknown" and (
            not isinstance(version_reason, str) or not version_reason.strip()
        ):
            raise InTreeArtifactMissing(
                f"in-tree SBOM artifact for {name} has an unknown version "
                "without a reason."
            )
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
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        scrubbed = scrub(str(path.resolve()), source_root, build_root)
        component = {
            "name": name,
            "version": version,
            "purl": f"pkg:generic/{name}@{version}",
            "license": dependency_license({"name": name}),
            "files": [
                {
                    "path": str(scrubbed),
                    "relative": relative_filename(str(scrubbed)),
                    "sha256": digest,
                }
            ],
            "header_only": False,
            "artifact": str(scrubbed),
            "sha256": digest,
            "origin": "in-tree",
        }
        if version.lower() == "unknown":
            component["version_reason"] = version_reason.strip()
        components.append(component)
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
    parser.add_argument("--license", default="MIT")
    parser.add_argument("--cdx", type=Path, required=True)
    parser.add_argument("--spdx", type=Path, required=True)
    parser.add_argument("--spdx3", type=Path, required=True)
    parser.add_argument("--sha", type=Path, required=True)
    parser.add_argument("--header", type=Path, required=True)
    parser.add_argument("--depfile", type=Path)
    parser.add_argument("--in-tree-manifest", type=Path)
    parser.add_argument(
        "--source-distribution",
        action="store_true",
        help="record dependency metadata without host-compiled artifact hashes",
    )
    args = parser.parse_args()

    root = args.source_root.resolve()
    build_root = args.meson_info.resolve().parent
    dependencies = read_json(args.meson_info, "intro-dependencies.json", [])
    targets = target_outputs(read_json(args.meson_info, "intro-targets.json", []))
    manifest = (
        json.loads(args.in_tree_manifest.read_text(encoding="utf-8"))
        if args.in_tree_manifest is not None
        else []
    )
    if not isinstance(manifest, list):
        raise SystemExit("--in-tree-manifest must be a JSON list")
    project = read_json(args.meson_info, "intro-projectinfo.json", {})
    options = sorted(
        scrub(
            read_json(args.meson_info, "intro-buildoptions.json", []),
            root,
            build_root,
        ),
        key=canonical,
    )
    compilers = scrub(
        read_json(args.meson_info, "intro-compilers.json", {}), root, build_root
    )
    try:
        components = (
            collect_source_components(dependencies)
            if args.source_distribution
            else collect_components(dependencies, root, build_root, targets=targets)
        )
        if manifest and not args.source_distribution:
            by_name = {item["name"].lower(): item for item in components}
            for extra in components_from_manifest(manifest, root, build_root):
                by_name[extra["name"].lower()] = extra
            components = [by_name[name] for name in sorted(by_name)]
        components.extend(static_components(root, components, dependencies))
        components.sort(key=lambda item: item["name"].lower())
    except InTreeArtifactMissing as exc:
        raise SystemExit(str(exc)) from exc
    source_digest_value, source_scope = source_digest(root)
    commit, dirty = git_provenance(root, args.version)
    properties = [
        {"name": "gpridge:git-commit", "value": commit},
        {"name": "gpridge:git-dirty", "value": dirty},
        {"name": "gpridge:source-digest-scope", "value": source_scope},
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
    ]
    cdx_document = cyclonedx_document(
        args.name,
        args.version,
        args.license,
        components,
        properties,
        source_digest_value,
    )
    cdx = canonical(cdx_document)
    digest = hashlib.sha256(cdx).hexdigest()
    epoch, created = source_epoch()
    spdx = canonical(
        spdx2_document(
            args.name,
            args.version,
            args.license,
            components,
            created,
            digest,
            source_digest_value,
        )
    )
    spdx3 = canonical(
        spdx3_document(
            args.name,
            args.version,
            components,
            created,
            digest,
            source_digest_value,
        )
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
            *args.meson_info.glob("intro-*.json"),
            *(
                []
                if args.source_distribution
                else [
                    path
                    for dependency in dependencies
                    for path in _artifact_candidates(
                        dependency, build_root=build_root, targets=targets
                    )
                ]
            ),
            *(
                Path(entry["path"])
                for entry in manifest
                if isinstance(entry, dict) and isinstance(entry.get("path"), str)
            ),
        ]
        write_depfile(args.depfile, args.cdx, deps)


if __name__ == "__main__":
    main()
