# SPDX-License-Identifier: MIT
"""The reference calculator must not import torch."""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class UmaEngineImportTest(unittest.TestCase):
    def test_the_calculator_does_not_import_torch(self):
        text = (ROOT / "scripts/rgpot_uma_calculator.py").read_text()
        self.assertNotIn("import torch", text)


if __name__ == "__main__":
    unittest.main()
