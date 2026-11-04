"""Read the project version from the version line of project() in meson.build."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION_LINE = re.compile(
    r"^[ \t]*version: '([0-9]+\.[0-9]+\.[0-9]+)',[ \t]*$", re.MULTILINE
)


def project_version() -> str:
    found = VERSION_LINE.findall((ROOT / "meson.build").read_text(encoding="utf-8"))
    if len(found) != 1:
        raise SystemExit(
            f"meson.build must contain one project version line, found {found!r}"
        )
    return found[0]
