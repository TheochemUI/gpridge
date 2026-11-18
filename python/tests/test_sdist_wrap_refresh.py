# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Vendoring keeps source wraps and clears invalid generated redirects."""

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "vendor_sdist_deps", ROOT / "scripts/vendor_sdist_deps.py"
)
vendor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vendor)


class WrapRefreshTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.sub = self.root / "subprojects"
        self.sub.mkdir()
        subprocess.run(
            ["git", "init", "--quiet", str(self.root)], check=True, capture_output=True
        )
        self.parent_wrap = self.sub / "rgpot.wrap"
        self.parent_wrap.write_text("[wrap-git]\nurl = /unused\nrevision = expected\n")
        self.checkout = self.sub / "rgpot"
        self.checkout.mkdir()
        for relative in vendor.KEEP_TEST_INPUTS:
            if relative.parts[0] != "rgpot":
                continue
            required = self.sub / relative
            required.parent.mkdir(parents=True, exist_ok=True)
            required.touch()
        self.redirect = self.sub / "potentials-schema.wrap"
        self.redirect.write_text(
            "[wrap-redirect]\nfilename = rgpot/subprojects/potentials-schema.wrap\n"
        )
        self.track(self.parent_wrap)

    def track(self, path):
        subprocess.run(
            ["git", "-C", str(self.root), "add", "--", str(path)],
            check=True,
            capture_output=True,
        )

    def refresh(self):
        with patch.object(vendor, "ROOT", self.root):
            vendor.refresh_stale_wraps()

    def test_unrecorded_checkout_clears_its_generated_redirect(self):
        self.refresh()
        self.assertFalse(self.checkout.exists())
        self.assertFalse(self.redirect.exists())
        self.assertTrue(self.parent_wrap.is_file())

    def test_current_checkout_keeps_its_redirect(self):
        (self.checkout / ".gpridge-wrap-revision").write_text("expected\n")
        target = self.checkout / "subprojects/potentials-schema.wrap"
        target.parent.mkdir()
        target.write_text("[wrap-git]\nurl = /unused\nrevision = schema\n")
        self.refresh()
        self.assertTrue(target.is_file())
        self.assertTrue(self.redirect.is_file())

    def test_tracked_redirect_is_preserved(self):
        self.track(self.redirect)
        self.refresh()
        self.assertFalse(self.checkout.exists())
        self.assertTrue(self.redirect.is_file())

    def test_redirect_to_another_checkout_is_preserved(self):
        self.redirect.write_text(
            "[wrap-redirect]\nfilename = other/subprojects/schema.wrap\n"
        )
        self.refresh()
        self.assertFalse(self.checkout.exists())
        self.assertTrue(self.redirect.is_file())


if __name__ == "__main__":
    unittest.main()
