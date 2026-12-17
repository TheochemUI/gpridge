# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
"""Verify that every external GitHub Actions reference is pinned to a 40-char commit SHA."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_workflow_pins.py"


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_workflow_pins", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WorkflowPinsTest(unittest.TestCase):
    def test_repo_workflows_are_all_sha_pinned(self):
        checker = _load_checker()
        self.assertEqual(
            checker.check_workflows_dir(ROOT / ".github" / "workflows"), []
        )

    def test_floating_tag_is_rejected_and_local_or_sha_accepted(self):
        checker = _load_checker()
        with tempfile.TemporaryDirectory() as tmp:
            wf = Path(tmp) / "sample.yml"
            wf.write_text(
                "\n".join(
                    [
                        "jobs:",
                        "  build:",
                        "    steps:",
                        "      - uses: ./local-action",
                        "      - uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262 # v4",
                        "      - uses: actions/setup-python@v5",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            errors = checker.check_workflow_file(wf)
            self.assertEqual(len(errors), 1)
            self.assertIn("actions/setup-python@v5", errors[0])


if __name__ == "__main__":
    unittest.main()
