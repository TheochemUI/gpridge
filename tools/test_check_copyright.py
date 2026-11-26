#!/usr/bin/env python3
"""Meson build directories are skipped by what they contain, not by name.

A build directory named ``b`` holds generated copies of upstream headers.
Those copies are not source. A directory with the same name and no Meson
metadata is source and stays in the scan.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools" / "check_copyright.py"
# Split so this source line is not itself a foreign copyright notice.
FOREIGN = "".join(["Copy", "right (c) not the project"])


def load():
    spec = importlib.util.spec_from_file_location("check_copyright", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_meson_build_dir_named_b_is_skipped() -> None:
    checker = load()
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        write(root / "keep" / "note.txt", FOREIGN + "\n")
        write(root / "b" / "meson-info" / "intro-projectinfo.json", "{}\n")
        write(root / "b" / "generated.h", FOREIGN + "\n")
        write(root / "core" / "meson-private" / "coredata.dat", "\n")
        write(root / "core" / "generated.h", FOREIGN + "\n")
        found = checker.offenders(str(root))
        assert found == [f"keep/note.txt:1: {FOREIGN}"], found


def test_plain_directory_named_b_is_scanned() -> None:
    checker = load()
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        write(root / "b" / "source.h", FOREIGN + "\n")
        found = checker.offenders(str(root))
        assert found == [f"b/source.h:1: {FOREIGN}"], found


def main() -> int:
    test_meson_build_dir_named_b_is_skipped()
    test_plain_directory_named_b_is_scanned()
    print("test_check_copyright: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
