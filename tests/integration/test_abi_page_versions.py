"""The native library ABI page copies no ABI stamp into its prose."""

import re
import unittest
from pathlib import Path

PAGE = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "orgmode"
    / "reference"
    / "native_library_abi.org"
)
BLOCK = re.compile(r"^#\+begin_(\w+).*?^#\+end_\1", re.MULTILINE | re.DOTALL | re.I)
STAMP = re.compile(r"\b[0-9]+\.[0-9]+/[0-9]+\b")


class AbiPageVersionTest(unittest.TestCase):
    def test_prose_does_not_hold_an_abi_stamp(self):
        prose = BLOCK.sub("", PAGE.read_text(encoding="utf-8"))
        found = [
            f"{prose.count(chr(10), 0, m.start()) + 1}: {m.group()}"
            for m in STAMP.finditer(prose)
        ]
        self.assertEqual(
            found,
            [],
            "an rgmin header stamp written into the prose goes stale when "
            "subprojects/rgmin.wrap moves; point at the start-up report instead",
        )


if __name__ == "__main__":
    unittest.main()
