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


if __name__ == "__main__":
    import tomllib

    version = project_version()
    crate = ROOT / "rust" / "gpridge-sys" / "Cargo.toml"
    with crate.open("rb") as stream:
        crate_version = tomllib.load(stream)["package"]["version"]
    if crate_version != version:
        raise SystemExit(
            f"meson.build ({version}) and {crate.relative_to(ROOT)} "
            f"({crate_version}) disagree"
        )
    print(version)
