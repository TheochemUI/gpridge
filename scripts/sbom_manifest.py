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


def main(argv: list[str]) -> None:
    out = Path(argv[1])
    rows = []
    for spec in argv[2:]:
        parts = spec.split("@@", 3)
        if len(parts) != len(FIELDS) or not parts[0] or not parts[3]:
            raise SystemExit(f"malformed in-tree SBOM library row: {spec!r}")
        rows.append(dict(zip(FIELDS, parts)))
    data = json.dumps(sorted(rows, key=lambda item: item["name"]), sort_keys=True)
    data += "\n"
    if out.is_file() and out.read_text(encoding="utf-8") == data:
        return
    out.write_text(data, encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv)
