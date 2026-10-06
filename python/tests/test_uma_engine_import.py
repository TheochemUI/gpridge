# SPDX-License-Identifier: MIT
"""The reference calculator binds torch and one compute thread."""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class UmaEngineImportTest(unittest.TestCase):
    def test_the_calculator_imports_torch_and_sets_one_thread(self):
        text = (ROOT / "scripts/rgpot_uma_calculator.py").read_text()
        self.assertIn("import torch", text)
        self.assertIn("torch.set_num_threads(1)", text)
        self.assertIn("torch.set_num_interop_threads(1)", text)


if __name__ == "__main__":
    unittest.main()
