#!/usr/bin/env python3
"""Generate deterministic CycloneDX and SPDX build SBOMs from Meson data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SPDX3_CONTEXT = "https://spdx.org/rdf/3.0.1/spdx-context.jsonld"
UUID_NAMESPACE = uuid.UUID("d12c991e-e903-5f7d-9718-852ee3cc4955")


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
        value = value.replace(variant, replacement)
    return value


def scrub(value: Any, source_root: Path, build_root: Path) -> Any:
    """Remove this build's roots and exact user path segments."""
    if isinstance(value, str):
        result = _replace_path(value, source_root, "/source")
        result = _replace_path(result, build_root, "/build")
        result = _replace_path(result, Path.home(), "/home/<user>")
        usernames = {
            item
            for item in (os.environ.get("USER"), os.environ.get("USERNAME"))
            if item
        }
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


def git_commit(root: Path, fallback: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return fallback


def _tokens(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _tokens(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tokens(item)


def _artifact_candidates(dependency: dict[str, Any]) -> list[Path]:
    search_dirs: list[Path] = []
    library_names: list[str] = []
    candidates: list[Path] = []
    for token in _tokens(dependency):
        if token.startswith("-L") and len(token) > 2:
            search_dirs.append(Path(token[2:]))
        elif token.startswith("-l") and len(token) > 2:
            library_names.append(token[2:])
        elif token == "-fopenmp":
            library_names.extend(("gomp", "omp"))
        else:
            candidate = Path(token)
            if candidate.is_absolute() and candidate.is_file():
                candidates.append(candidate)
    search_dirs.extend(
        Path(item)
        for item in (
            "/usr/lib",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/local/lib",
            "/lib",
            "/lib/x86_64-linux-gnu",
        )
    )
    for name in library_names:
        for directory in search_dirs:
            for pattern in (f"lib{name}.so", f"lib{name}.so.*", f"lib{name}.a"):
                candidates.extend(directory.glob(pattern))
    return sorted(
        {path.resolve() for path in candidates if path.is_file()},
        key=lambda path: str(path),
    )


def _artifact(dependency: dict[str, Any]) -> tuple[Path, str] | None:
    candidates = _artifact_candidates(dependency)
    if not candidates:
        return None
    path = candidates[0]
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def _safe_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9.-]+", "-", value).strip("-.")
    return cleaned or "component"


def collect_components(
    dependencies: list[dict[str, Any]], source_root: Path, build_root: Path
) -> list[dict[str, str]]:
    components: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for dependency in sorted(dependencies, key=lambda item: item.get("name", "")):
        name = dependency.get("name")
        version = dependency.get("version")
        if not isinstance(name, str) or not name:
            continue
        if not isinstance(version, str) or not version or version.lower() == "unknown":
            continue
        found = _artifact(dependency)
        if found is None or (name, version) in seen:
            continue
        seen.add((name, version))
        artifact, digest = found
        components.append(
            {
                "name": name,
                "version": version,
                "purl": f"pkg:generic/{name}@{version}",
                "artifact": scrub(str(artifact), source_root, build_root),
                "sha256": digest,
            }
        )
    return components


def cyclonedx_document(
    name: str,
    version: str,
    license_text: str,
    components: list[dict[str, str]],
    properties: list[dict[str, str]],
    source_digest: str,
) -> dict[str, Any]:
    payload = {
        "name": name,
        "version": version,
        "components": components,
        "properties": properties,
        "source": source_digest,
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
                "hashes": [{"alg": "SHA-256", "content": source_digest}],
                "properties": properties,
            }
        },
        "components": [
            {
                "bom-ref": item["purl"],
                "type": "library",
                "name": item["name"],
                "version": item["version"],
                "purl": item["purl"],
                "hashes": [{"alg": "SHA-256", "content": item["sha256"]}],
                "properties": [
                    {"name": "gpridge:artifact-path", "value": item["artifact"]}
                ],
            }
            for item in components
        ],
        "dependencies": [
            {
                "ref": f"pkg:generic/{name}@{version}",
                "dependsOn": [item["purl"] for item in components],
            }
        ],
    }


def spdx2_document(
    name: str,
    version: str,
    license_text: str,
    components: list[dict[str, str]],
    created: str,
    namespace_digest: str,
    source_digest: str,
) -> dict[str, Any]:
    root_id = f"SPDXRef-Package-{_safe_id(name)}"
    packages = [
        {
            "SPDXID": root_id,
            "name": name,
            "versionInfo": version,
            "downloadLocation": "NOASSERTION",
            "licenseConcluded": license_text,
            "licenseDeclared": license_text,
            "checksums": [{"algorithm": "SHA256", "checksumValue": source_digest}],
        }
    ]
    files: list[dict[str, Any]] = []
    relationships = [
        {
            "spdxElementId": "SPDXRef-DOCUMENT",
            "relationshipType": "DESCRIBES",
            "relatedSpdxElement": root_id,
        }
    ]
    for index, item in enumerate(components):
        package_id = f"SPDXRef-Package-{index}-{_safe_id(item['name'])}"
        file_id = f"SPDXRef-File-{index}-{_safe_id(item['name'])}"
        packages.append(
            {
                "SPDXID": package_id,
                "name": item["name"],
                "versionInfo": item["version"],
                "downloadLocation": "NOASSERTION",
                "checksums": [{"algorithm": "SHA256", "checksumValue": item["sha256"]}],
                "externalRefs": [
                    {
                        "referenceCategory": "PACKAGE-MANAGER",
                        "referenceType": "purl",
                        "referenceLocator": item["purl"],
                    }
                ],
            }
        )
        files.append(
            {
                "SPDXID": file_id,
                "fileName": item["artifact"],
                "checksums": [{"algorithm": "SHA256", "checksumValue": item["sha256"]}],
            }
        )
        relationships.extend(
            [
                {
                    "spdxElementId": root_id,
                    "relationshipType": "DEPENDS_ON",
                    "relatedSpdxElement": package_id,
                },
                {
                    "spdxElementId": package_id,
                    "relationshipType": "CONTAINS",
                    "relatedSpdxElement": file_id,
                },
            ]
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
        "createdBy": ["https://gpridge.org/tool/gpridge-sbom"],
        "specVersion": "3.0.1",
    }


def spdx3_document(
    name: str,
    version: str,
    components: list[dict[str, str]],
    created: str,
    namespace_digest: str,
    source_digest: str,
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
            "type": "software_Package",
            "spdxId": root_id,
            "name": name,
            "creationInfo": creation,
            "software_packageVersion": version,
            "verifiedUsing": [
                {
                    "type": "Hash",
                    "algorithm": "sha256",
                    "hashValue": source_digest,
                }
            ],
        },
    ]
    package_ids: list[str] = []
    for index, item in enumerate(components):
        package_id = f"{namespace}#package-{index}-{_safe_id(item['name'])}"
        file_id = f"{namespace}#file-{index}-{_safe_id(item['name'])}"
        package_ids.append(package_id)
        digest = {
            "type": "Hash",
            "algorithm": "sha256",
            "hashValue": item["sha256"],
        }
        graph.extend(
            [
                {
                    "type": "software_Package",
                    "spdxId": package_id,
                    "name": item["name"],
                    "creationInfo": creation,
                    "software_packageVersion": item["version"],
                    "software_packageUrl": item["purl"],
                    "verifiedUsing": [digest],
                },
                {
                    "type": "software_File",
                    "spdxId": file_id,
                    "name": item["artifact"],
                    "creationInfo": creation,
                    "verifiedUsing": [digest],
                },
                {
                    "type": "Relationship",
                    "spdxId": f"{namespace}#contains-{index}",
                    "creationInfo": creation,
                    "from": package_id,
                    "relationshipType": "contains",
                    "to": [file_id],
                },
            ]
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
    args = parser.parse_args()

    root = args.source_root.resolve()
    build_root = args.meson_info.resolve().parent
    dependencies = read_json(args.meson_info, "intro-dependencies.json", [])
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
    components = collect_components(dependencies, root, build_root)
    source_file = root / "meson.build"
    source_digest = hashlib.sha256(source_file.read_bytes()).hexdigest()
    properties = [
        {"name": "gpridge:git-commit", "value": git_commit(root, args.version)},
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
        source_digest,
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
            source_digest,
        )
    )
    spdx3 = canonical(
        spdx3_document(
            args.name,
            args.version,
            components,
            created,
            digest,
            source_digest,
        )
    )
    for path, data in ((args.cdx, cdx), (args.spdx, spdx), (args.spdx3, spdx3)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    args.sha.write_text(digest + "\n", encoding="utf-8")
    args.header.write_text(
        "#ifndef GPR_SBOM_DIGEST_H\n#define GPR_SBOM_DIGEST_H\n"
        f'#define GPR_SBOM_SHA256 "{digest}"\n'
        f'#define GPR_SOURCE_DATE_EPOCH "{epoch}"\n'
        "#endif\n",
        encoding="utf-8",
    )
    if args.depfile is not None:
        deps = [
            root / "meson.build",
            root / "meson_options.txt",
            root / "pyproject.toml",
            *args.meson_info.glob("intro-*.json"),
            *(
                path
                for dependency in dependencies
                for path in _artifact_candidates(dependency)
            ),
        ]
        write_depfile(args.depfile, args.cdx, deps)


if __name__ == "__main__":
    main()
