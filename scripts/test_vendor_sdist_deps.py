#!/usr/bin/env python3
"""Check that source pruning retains inputs consumed by dependency tests."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import vendor_sdist_deps as vendor


class DependencyTestInputs(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.sub = self.root / "subprojects"
        self.sub.mkdir()
        self.root_patch = patch.object(vendor, "ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)

    def write(self, relative, data=b"fixture\n"):
        path = self.sub / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_pruning_preserves_exact_workflow_and_schema_inputs(self):
        originals = {}
        for index, relative in enumerate(vendor.KEEP_TEST_INPUTS):
            path = self.write(relative, f"required input {index}\n".encode())
            path.chmod(0o755)
            originals[path] = (path.read_bytes(), path.stat().st_mode & 0o777)
        unused = [
            self.write("anneal/.github/ISSUE_TEMPLATE/problem.md"),
            self.write("rgpot/CppCore/tests/large-fixture.bin"),
            self.write("rgpot/CppCore/examples/demo.cpp"),
            self.write("rgpot/tests/test_binding.py"),
        ]
        vendor.prune_unneeded_trees()
        vendor.drop_cpp_test_trees()
        for path, (data, mode) in originals.items():
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(path.stat().st_mode & 0o777, mode)
        for path in unused:
            self.assertFalse(path.exists(), path)

    def test_matching_stamp_with_missing_test_input_refreshes_wrap(self):
        self.write("anneal.wrap", b"[wrap-git]\ndirectory = anneal\nrevision = pinned\n")
        checkout = self.write("anneal/.gpridge-wrap-revision", b"pinned\n").parent
        with patch.object(vendor, "remove_stale_wrap_redirects") as redirects:
            vendor.refresh_stale_wraps()
        self.assertFalse(checkout.exists())
        redirects.assert_called_once_with({"anneal"})


if __name__ == "__main__":
    unittest.main()
