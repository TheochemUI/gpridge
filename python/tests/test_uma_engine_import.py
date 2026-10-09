# SPDX-License-Identifier: MIT
"""The reference calculator binds torch and one compute thread."""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class UmaEngineImportTest(unittest.TestCase):
    def test_the_calculator_imports_torch_and_sets_one_thread(self):
        text = (ROOT / "scripts/rgpot_uma_calculator.py").read_text()
        init = text.split("def __init__(", 1)[1].split("ctypes.CDLL", 1)[0]
        self.assertLess(
            init.index("import torch"), init.index("torch.set_num_threads(1)")
        )
        self.assertIn("torch.set_num_interop_threads(1)", init)
        for banned in (
            "_advise_extension_pages",
            "posix_fadvise",
            "rglob",
            "libtorch_cpu",
            "libtorch_python",
        ):
            self.assertNotIn(banned, init)

    def test_the_calculator_does_not_readahead_torch(self):
        text = (ROOT / "scripts/rgpot_uma_calculator.py").read_text()
        self.assertNotIn("_advise_extension_pages", text)
        self.assertNotIn("posix_fadvise", text)

    def test_outer_step_records_the_climbing_image_gradient(self):
        text = (ROOT / "gpr/neb/GPNEB.cpp").read_text()
        predict = text.index("model.gp().calculatePotentialDispatched(probe)")
        record = text.index('record.add("ci_gp_gradient", gp_gradient)', predict)
        self.assertLess(predict, record)
        self.assertIn("observationGradient(probe)", text[predict:record])


if __name__ == "__main__":
    unittest.main()
