# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers

"""The interposition check compares call counts and band digests."""

from __future__ import annotations

import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_gp_neb_eigen_interposition.py"

REPORT = """\
GP-OIE NEB trajectory {gp_oie_trajectory}
GP-OIE NEB path {gp_oie_path}
GP-OIE NEB (potential) trajectory {potential_trajectory}
GP-OIE NEB (potential) path {potential_path}
OCINEB: barrier 1.0000 after {calls} calls (1 bursts, 1 dimer calls)
OCINEB trajectory {ocineb_trajectory}
OCINEB path {ocineb_path}
"""

MATCHING = {
    "calls": 55,
    "gp_oie_trajectory": "798f75080f7de1d3",
    "gp_oie_path": "27cd5f34f1089622",
    "potential_trajectory": "5e9c764cb43b9ad3",
    "potential_path": "27cd5f34f1089622",
    "ocineb_trajectory": "c42122e173ef5df1",
    "ocineb_path": "e3489f96a3626b00",
}


def write_executable(directory: Path, name: str, fields: dict[str, object]) -> Path:
    path = directory / name
    path.write_text("#!/bin/sh\ncat <<'EOF'\n" + REPORT.format(**fields) + "EOF\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def run_check(baseline: Path, vectorized: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(baseline), str(vectorized)],
        text=True,
        capture_output=True,
        check=False,
    )


class EigenInterpositionCheckTest(unittest.TestCase):
    def test_matching_counts_and_digests_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = write_executable(root, "baseline", MATCHING)
            vectorized = write_executable(root, "vectorized", MATCHING)
            result = run_check(baseline, vectorized)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_same_count_different_ocineb_digest_fails(self):
        changed = dict(MATCHING)
        changed["ocineb_path"] = "0000000000000001"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = write_executable(root, "baseline", MATCHING)
            vectorized = write_executable(root, "vectorized", changed)
            result = run_check(baseline, vectorized)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("OCINEB path digest", result.stderr)
        self.assertIn("e3489f96a3626b00", result.stderr)
        self.assertIn("0000000000000001", result.stderr)

    def test_same_ocineb_count_different_gp_oie_digest_fails(self):
        changed = dict(MATCHING)
        changed["gp_oie_trajectory"] = "1111111111111111"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = write_executable(root, "baseline", MATCHING)
            vectorized = write_executable(root, "vectorized", changed)
            result = run_check(baseline, vectorized)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("GP-OIE NEB trajectory digest", result.stderr)

    def test_different_call_count_still_fails(self):
        changed = dict(MATCHING)
        changed["calls"] = 54
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            baseline = write_executable(root, "baseline", MATCHING)
            vectorized = write_executable(root, "vectorized", changed)
            result = run_check(baseline, vectorized)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("55", result.stderr)
        self.assertIn("54", result.stderr)


if __name__ == "__main__":
    unittest.main()
