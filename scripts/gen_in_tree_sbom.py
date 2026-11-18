#!/usr/bin/env python3
"""Generate a deterministic build SBOM from Meson introspection data."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


def read_json(directory: Path, name: str, default):
    path = directory / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


def canonical(value) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def scrub(value, root: Path):
    """Keep introspection useful without publishing machine-specific paths."""
    if isinstance(value, str):
        home = str(Path.home())
        result = value.replace(str(root), "/source").replace(home, "/home")
        for username in (os.environ.get("USER"), os.environ.get("USERNAME")):
            if username:
                result = re.sub(re.escape(username), "<user>", result, flags=re.IGNORECASE)
        return result
    if isinstance(value, list):
        return [scrub(item, root) for item in value]
    if isinstance(value, dict):
        return {key: scrub(item, root) for key, item in value.items()}
    return value


def git_identity(root: Path, fallback: str) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(root), "describe", "--always", "--dirty"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return fallback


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
    args = parser.parse_args()

    info = args.meson_info
    project = read_json(info, "intro-projectinfo.json", {})
    dependencies = read_json(info, "intro-dependencies.json", [])
    options = read_json(info, "intro-buildoptions.json", [])
    compilers = scrub(read_json(info, "intro-compilers.json", {}), args.source_root)
    components = []
    for dependency in sorted(dependencies, key=lambda item: item.get("name", "")):
        name = dependency.get("name")
        version = dependency.get("version")
        if not isinstance(name, str) or not name or not isinstance(version, str) or not version:
            continue
        identity = f"{name}@{version}".encode()
        components.append(
            {
                "type": "library",
                "name": name,
                "version": version,
                "purl": f"pkg:generic/{name}@{version}",
                "licenses": [{"expression": "NOASSERTION"}],
                "hashes": [{"alg": "SHA-256", "content": hashlib.sha256(identity).hexdigest()}],
            }
        )
    properties = [
        {"name": "gpridge:git-describe", "value": git_identity(args.source_root, args.version)},
        {"name": "gpridge:meson-project-version", "value": str(project.get("version", args.version))},
        {"name": "gpridge:compilers", "value": json.dumps(compilers, sort_keys=True)},
        {"name": "gpridge:build-options", "value": json.dumps(options, sort_keys=True)},
    ]
    document = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.5",
        "serialNumber": f"urn:uuid:{hashlib.sha256((args.name + args.version).encode()).hexdigest()[:32]}",
        "version": 1,
        "metadata": {
            "component": {
                "type": "library",
                "name": args.name,
                "version": args.version,
                "licenses": [{"expression": args.license}],
                "properties": properties,
            }
        },
        "components": components,
    }
    cdx = canonical(document)
    digest = hashlib.sha256(cdx).hexdigest()
    spdx = canonical(
        {
            "SPDXID": "SPDXRef-DOCUMENT",
            "spdxVersion": "SPDX-2.3",
            "name": args.name,
            "dataLicense": "CC0-1.0",
            "documentNamespace": "https://gpridge.org/sbom/" + digest,
            "creationInfo": {"created": "1970-01-01T00:00:00Z", "creators": ["Tool: gpridge"]},
            "packages": [],
            "relationships": [],
        }
    )
    spdx3 = canonical(
        {
            "@context": "https://spdx.org/rdf/3.0.1/spdx-context.jsonld",
            "@graph": [{"@id": "urn:uuid:" + digest, "@type": "SpdxDocument", "name": args.name}],
        }
    )
    for path, data in ((args.cdx, cdx), (args.spdx, spdx), (args.spdx3, spdx3)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    args.sha.parent.mkdir(parents=True, exist_ok=True)
    args.sha.write_text(digest + "\n", encoding="utf-8")
    args.header.parent.mkdir(parents=True, exist_ok=True)
    args.header.write_text(
        "#ifndef GPR_SBOM_DIGEST_H\n#define GPR_SBOM_DIGEST_H\n"
        f'#define GPR_SBOM_SHA256 "{digest}"\n'
        '#define GPR_SOURCE_DATE_EPOCH ""\n#endif\n',
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
