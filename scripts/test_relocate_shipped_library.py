#!/usr/bin/env python3
# Copyright (c) gpridge developers
"""Unit tests for scripts/relocate_shipped_library.py."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "relocate_shipped_library",
    Path(__file__).with_name("relocate_shipped_library.py"),
)
MOD = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MOD)


class RelocateShippedLibraryTest(unittest.TestCase):
    def test_install_run_path_drops_absolute_and_parent_entries(self) -> None:
        current = (
            "$ORIGIN:$ORIGIN/nested:$ORIGIN/../escape:/cvmfs/eessi/lib:/opt/capnp/lib"
        )
        self.assertEqual(MOD.install_run_path(current), "$ORIGIN:$ORIGIN/nested")

    def test_preserve_external_run_path_keeps_prefix_drops_build_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build = Path(tmp) / "build"
            sub = build / "subprojects" / "rgpot"
            ext1 = Path(tmp) / "capnp" / "lib"
            ext2 = Path(tmp) / "libtorch" / "lib"
            for p in (sub, ext1, ext2):
                p.mkdir(parents=True, exist_ok=True)
            current = ":".join(
                [
                    "$ORIGIN",
                    "$ORIGIN/sub",
                    "$ORIGIN/../lib64",
                    str(build),
                    str(sub),
                    str(ext1),
                    str(ext2),
                    str(ext1),
                ]
            )
            got = MOD.preserve_external_run_path(current, str(build))
            self.assertEqual(
                got,
                ":".join(
                    ["$ORIGIN", "$ORIGIN/sub", str(ext1.resolve()), str(ext2.resolve())]
                ),
            )


if __name__ == "__main__":
    unittest.main()
