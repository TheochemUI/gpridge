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
        self.assertLess(init.index("_advise_extension_pages("), init.index("import torch"))
        self.assertNotIn("rglob", init)
        self.assertNotIn("libtorch_cpu", init)
        self.assertIn("import torch", init)
        self.assertIn("torch.set_num_threads(1)", init)
        self.assertIn("torch.set_num_interop_threads(1)", init)

    def test_extension_advice_does_not_read_libtorch_cpu(self):
        import os
        import tempfile

        source = (ROOT / "scripts/rgpot_uma_calculator.py").read_text()
        start = source.index("def _advise_extension_pages")
        end = source.index("\nclass ", start)
        namespace = {"Path": Path, "os": os}
        exec(source[start:end], namespace)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            library = root / "lib"
            library.mkdir()
            cpu = library / "libtorch_cpu.so"
            cpu.write_bytes(b"C" * 5000)
            (library / "libtorch_python.so").write_bytes(b"P" * 32)
            before = cpu.stat().st_atime_ns
            namespace["_advise_extension_pages"](root)
            self.assertEqual(cpu.stat().st_atime_ns, before)


if __name__ == "__main__":
    unittest.main()
