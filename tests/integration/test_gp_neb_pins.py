#!/usr/bin/env python3
"""Every GP-NEB backend pins call counts and trajectory/path digests."""

from __future__ import annotations

import json
import os
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TESTS_MESON = ROOT / "tests" / "meson.build"

BACKENDS = ("eigen", "cholmod", "scalapack")
COUNT_KEYS = ("gp_oie", "ocineb", "fortran_gp_oie", "fortran_ocineb")
DIGEST_KEYS = (
    "gp_oie_trajectory",
    "gp_oie_path",
    "gp_oie_potential_trajectory",
    "gp_oie_potential_path",
    "ocineb_trajectory",
    "ocineb_path",
)
REQUIRED_TESTS = {
    "test_capi_gp_neb",
    "test_gp_neb_eigen_interposition",
    "test_fortran_gp_neb",
}
HEX_DIGEST = re.compile(r"^0x[0-9a-f]{16}$")


def parse_gp_neb_pins(text: str) -> dict[str, dict[str, object]]:
    match = re.search(
        r"^gp_neb_pins\s*=\s*\{(.*?)^\}",
        text,
        re.MULTILINE | re.DOTALL,
    )
    if match is None:
        raise AssertionError("gp_neb_pins block not found in tests/meson.build")
    block = match.group(1)
    pins: dict[str, dict[str, object]] = {}
    for backend_match in re.finditer(
        r"'(\w+)'\s*:\s*\{(.*?)\}",
        block,
        re.DOTALL,
    ):
        backend = backend_match.group(1)
        body = backend_match.group(2)
        entry: dict[str, object] = {}
        for item in re.finditer(r"'(\w+)'\s*:\s*('0x[0-9a-fA-F]+'|\d+)", body):
            key, raw = item.group(1), item.group(2)
            entry[key] = raw.strip("'") if raw.startswith("'") else int(raw)
        pins[backend] = entry
    return pins


class GpNebPinsTest(unittest.TestCase):
    def test_every_backend_pins_counts_and_digests_without_skip_branch(self):
        text = TESTS_MESON.read_text(encoding="utf-8")
        self.assertNotIn("gp_neb_has_digests", text)
        self.assertNotIn("Skipping test_capi_gp_neb", text)
        self.assertNotIn("gp_neb_pins.get(linalg_backend, gp_neb_pins['eigen'])", text)
        self.assertIn(
            "gp_neb_pins in tests/meson.build has no pins for linalg_backend=",
            text,
        )
        self.assertIn(
            "gp_neb_pins in tests/meson.build is missing @0@ for linalg_backend=@1@",
            text,
        )

        pins = parse_gp_neb_pins(text)
        for backend in BACKENDS:
            self.assertIn(backend, pins, f"missing {backend} in gp_neb_pins")
            entry = pins[backend]
            for key in COUNT_KEYS:
                self.assertIn(key, entry, f"{backend} missing count {key}")
                self.assertIsInstance(entry[key], int)
                self.assertGreater(entry[key], 0)
            self.assertEqual(entry["gp_oie"], 32)
            self.assertLessEqual(entry["ocineb"], 56)
            for key in DIGEST_KEYS:
                self.assertIn(key, entry, f"{backend} missing digest {key}")
                value = entry[key]
                self.assertIsInstance(value, str)
                self.assertRegex(value, HEX_DIGEST)
                self.assertNotEqual(int(value, 16), 0)

    def test_configured_build_registers_all_gp_neb_tests(self):
        build_root = os.environ.get("GPR_TEST_BUILD_ROOT") or os.environ.get(
            "MESON_BUILD_ROOT"
        )
        if not build_root:
            return
        intro_tests = Path(build_root) / "meson-info" / "intro-tests.json"
        self.assertTrue(intro_tests.is_file(), f"missing {intro_tests}")
        tests = json.loads(intro_tests.read_text(encoding="utf-8"))
        names = {test["name"] for test in tests}
        missing = sorted(REQUIRED_TESTS - names)
        self.assertEqual(
            missing,
            [],
            f"GP-NEB tests missing from {build_root}: {missing}",
        )


if __name__ == "__main__":
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
        os.environ["GPR_TEST_BUILD_ROOT"] = sys.argv.pop(1)
    unittest.main()
