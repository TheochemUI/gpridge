# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers

"""Custom easyblock selection keeps tagged-source and test settings intact."""

import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location(
    "generate_easyconfig", Path(__file__).with_name("generate_easyconfig.py")
)
GEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GEN)
TAG = "v" + GEN.VERSION.search((GEN.ROOT / "meson.build").read_text()).group(1)


class CustomEasyconfigTest(unittest.TestCase):
    def test_custom_block_keeps_source_and_full_test_command(self):
        text = GEN.render_recipe(
            TAG, "release.tar.gz", "a" * 64, "eigen", "EB_gpridge"
        )
        values = {}
        exec(compile(text, "generated.eb", "exec"), values)
        self.assertEqual(values["easyblock"], "EB_gpridge")
        self.assertEqual(values["sources"], ["release.tar.gz"])
        self.assertEqual(values["checksums"], ["a" * 64])
        self.assertEqual(
            values["runtest"],
            "meson test --no-rebuild --print-errorlogs --num-processes=4",
        )
        self.assertEqual(values["test_num_processes"], 4)
        self.assertFalse(values["python_bindings"])

    def test_custom_distributed_block_selects_scalapack_and_mpi(self):
        values = {}
        text = GEN.render_recipe(
            TAG, "release.tar.gz", "a" * 64, "scalapack", "EB_gpridge"
        )
        exec(compile(text, "generated.eb", "exec"), values)
        self.assertIn("-Dlinalg_backend=scalapack", values["configopts"])
        self.assertIn("-Duse_mpi=true", values["configopts"])
        self.assertEqual(values["versionsuffix"], "-scalapack")

    def test_unknown_block_is_rejected(self):
        with self.assertRaises(ValueError):
            GEN.render_recipe(TAG, "release.tar.gz", "a" * 64, "eigen", "unlisted")


if __name__ == "__main__":
    unittest.main()
