#!/usr/bin/env python3
"""Unit checks for check_gprd_rpath.py without compiling a probe."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import check_gprd_rpath as check


def test_non_conda_prefix_without_openblas() -> None:
    with tempfile.NamedTemporaryFile() as raw:
        binary = Path(raw.name)
        libraries = {
            "libmpi.so.40": "/opt/slate/lib/libmpi.so.40",
            "libslate.so.2025": "/opt/slate/lib/libslate.so.2025",
        }
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(check, "_rpath_entries", return_value=["/opt/slate/lib"]),
            patch.object(check, "_ldd_report", return_value=(libraries, [])),
        ):
            assert check.main(["check_gprd_rpath.py", str(binary)]) == 0


def test_linked_openblas_must_resolve() -> None:
    with tempfile.NamedTemporaryFile() as raw:
        binary = Path(raw.name)
        libraries = {"libmpi.so.40": "/opt/slate/lib/libmpi.so.40"}
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(check, "_rpath_entries", return_value=["/opt/slate/lib"]),
            patch.object(
                check,
                "_ldd_report",
                return_value=(libraries, ["libopenblas.so.0"]),
            ),
        ):
            assert check.main(["check_gprd_rpath.py", str(binary)]) == 1


def main() -> int:
    test_non_conda_prefix_without_openblas()
    test_linked_openblas_must_resolve()
    print("test_check_gprd_rpath: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
