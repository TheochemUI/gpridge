# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The one nanobind that _core and the GIL probe both use.

Meson reads five fields from stdout: version, header include, robin_map
include, nb_combined.cpp, and the sha256 of the header tree. A missing
import is an error. The vendored wrap is not a fallback.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path


def header_sha256(include: Path | str) -> str:
    root = Path(include)
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise SystemExit(f"nanobind include tree is empty: {root}")
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def resolve() -> dict[str, str]:
    try:
        import nanobind
    except ImportError as exc:
        raise SystemExit(
            "nanobind is not importable by the Python that builds _core; "
            "refusing to fall back to the vendored wrap"
        ) from exc
    package = Path(nanobind.__file__).resolve().parent
    include = Path(nanobind.include_dir()).resolve()
    robin = package / "ext" / "robin_map" / "include"
    source = package / "src" / "nb_combined.cpp"
    cmake = package / "cmake"
    missing = [
        str(path)
        for path in (include / "nanobind" / "nanobind.h", source, robin)
        if not path.exists()
    ]
    if missing:
        raise SystemExit("nanobind package is incomplete: " + ", ".join(missing))
    return {
        "version": nanobind.__version__,
        "include": str(include),
        "robin": str(robin),
        "source": str(source),
        "header_sha256": header_sha256(include),
        "cmake": str(cmake),
        "srcdir": str(source.parent),
    }


def main() -> None:
    found = resolve()
    sys.stdout.write(
        "\n".join(
            [
                found["version"],
                found["include"],
                found["robin"],
                found["source"],
                found["header_sha256"],
                found["cmake"],
                found["srcdir"],
            ]
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
