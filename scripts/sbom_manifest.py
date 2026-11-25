#!/usr/bin/env python3
"""Write sbom-in-tree-libraries.json from name@@subproject@@crate@@path rows.

The file is rewritten only when its bytes change, so a reconfigure that
lists the same libraries does not make the SBOM target stale.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

FIELDS = ("name", "subproject", "crate", "path")


def _write_if_changed(out: Path, data: str) -> None:
    if out.is_file() and out.read_text(encoding="utf-8") == data:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(data, encoding="utf-8")


def main(argv: list[str]) -> None:
    if len(argv) >= 2 and argv[1] == "--remove":
        if len(argv) != 3:
            raise SystemExit("usage: sbom_manifest.py --remove <path>")
        Path(argv[2]).unlink(missing_ok=True)
        return
    if len(argv) >= 2 and argv[1] == "--python":
        if len(argv) != 8:
            raise SystemExit(
                "usage: sbom_manifest.py --python <out> <version> <include> <robin> <source> <header_sha256>"
            )
        out = Path(argv[2])
        payload = {
            "nanobind": {
                "version": argv[3],
                "include": argv[4],
                "robin": argv[5],
                "source": argv[6],
                "header_sha256": argv[7],
            }
        }
        _write_if_changed(out, json.dumps(payload, sort_keys=True) + "\n")
        return
    out = Path(argv[1])
    rows = []
    for spec in argv[2:]:
        parts = spec.split("@@", 3)
        if len(parts) != len(FIELDS) or not parts[0] or not parts[3]:
            raise SystemExit(f"malformed in-tree SBOM library row: {spec!r}")
        rows.append(dict(zip(FIELDS, parts)))
    data = json.dumps(sorted(rows, key=lambda item: item["name"]), sort_keys=True)
    data += "\n"
    _write_if_changed(out, data)


if __name__ == "__main__":
    main(sys.argv)
