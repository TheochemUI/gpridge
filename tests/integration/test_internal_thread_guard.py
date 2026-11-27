"""ScopedSerialEigenThreads stays internal to libgpr_optim."""

import contextlib
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import check_install_closure  # noqa: E402

GUARD = "ScopedSerialEigenThreads"
GUARD_HEADER = "gpr/linalg/SerialEigenThreads.h"


@contextlib.contextmanager
def in_repo():
    previous = os.getcwd()
    os.chdir(ROOT)
    try:
        yield
    finally:
        os.chdir(previous)


class InternalThreadGuardTest(unittest.TestCase):
    def test_no_installed_header_declares_the_guard(self):
        with in_repo():
            headers = (
                check_install_closure.installed() | check_install_closure.closure()
            )
            declaring = sorted(
                header
                for header in headers
                if GUARD in (ROOT / header).read_text(encoding="utf-8", errors="ignore")
            )
        self.assertEqual(
            declaring,
            [],
            "an installed header exposes a class that libgpr_optim does not export",
        )

    def test_the_guard_header_is_not_installed(self):
        with in_repo():
            headers = (
                check_install_closure.installed() | check_install_closure.closure()
            )
        self.assertTrue((ROOT / GUARD_HEADER).is_file())
        self.assertNotIn(GUARD_HEADER, headers)


if __name__ == "__main__":
    unittest.main()
