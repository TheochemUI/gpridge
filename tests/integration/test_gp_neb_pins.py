#!/usr/bin/env python3
"""Every GP-NEB backend pins call counts and trajectory/path digests."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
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
INTRO_TESTS = Path("meson-info") / "intro-tests.json"
BUILD_DIR_NAMES = ("bld", "build", "build-candidate", "builddir")


def resolve_build_root(root: Path = ROOT) -> Path:
    """The configured build that registers the GP-NEB tests.

    An explicit root that does not contain the meson test introspect is an
    error. With no explicit root, exactly one of the usual build directories
    qualifies. Zero or several is an error: the test does not pick one.
    """
    for key in ("GPR_TEST_BUILD_ROOT", "MESON_BUILD_ROOT"):
        raw = os.environ.get(key)
        if not raw:
            continue
        path = Path(raw)
        if (path / INTRO_TESTS).is_file():
            return path
        raise AssertionError(
            f"{key}={raw} has no {INTRO_TESTS.as_posix()}. Configure that "
            "build with -Dwith_tests=true so meson-info/intro-tests.json exists."
        )
    found = [root / name for name in BUILD_DIR_NAMES if (root / name / INTRO_TESTS).is_file()]
    if len(found) == 1:
        return found[0]
    if not found:
        raise AssertionError(
            "No GP-NEB build root. Set GPR_TEST_BUILD_ROOT to a meson build "
            f"that contains {INTRO_TESTS.as_posix()}, or configure exactly one "
            "of " + ", ".join(BUILD_DIR_NAMES) + "."
        )
    raise AssertionError(
        "Several GP-NEB build roots contain "
        f"{INTRO_TESTS.as_posix()}: "
        + ", ".join(str(path) for path in found)
        + ". Set GPR_TEST_BUILD_ROOT to the one this test should read."
    )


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

        # The three backends pin different OCINEB counts, and cholmod's
        # Fortran counts are not the eigen/scalapack pair.
        self.assertEqual(
            [pins[name]["ocineb"] for name in BACKENDS],
            [55, 53, 46],
        )
        self.assertEqual(pins["eigen"]["fortran_gp_oie"], 13)
        self.assertEqual(pins["scalapack"]["fortran_gp_oie"], 13)
        self.assertEqual(pins["cholmod"]["fortran_gp_oie"], 33)
        self.assertEqual(pins["eigen"]["fortran_ocineb"], 27)
        self.assertEqual(pins["scalapack"]["fortran_ocineb"], 27)
        self.assertEqual(pins["cholmod"]["fortran_ocineb"], 16)
        self.assertNotEqual(
            pins["cholmod"]["fortran_gp_oie"], pins["eigen"]["fortran_gp_oie"]
        )
        self.assertNotEqual(
            pins["cholmod"]["fortran_ocineb"], pins["eigen"]["fortran_ocineb"]
        )

    def test_configured_build_registers_all_gp_neb_tests(self):
        build_root = resolve_build_root()
        intro_tests = build_root / INTRO_TESTS
        self.assertTrue(intro_tests.is_file(), f"missing {intro_tests}")
        tests = json.loads(intro_tests.read_text(encoding="utf-8"))
        names = {test["name"] for test in tests}
        missing = sorted(REQUIRED_TESTS - names)
        self.assertEqual(
            missing,
            [],
            f"GP-NEB tests missing from {build_root}: {missing}",
        )


class DeterminismPageTest(unittest.TestCase):
    def test_page_documents_the_pin_and_interposition_checks(self):
        text = (ROOT / "docs" / "orgmode" / "howto" / "determinism.org").read_text(
            encoding="utf-8"
        )
        self.assertIn("=test_gp_neb_eigen_interposition=", text)
        self.assertIn("trajectory and path digests", text)
        self.assertIn("=test_gp_neb_pins=", text)
        self.assertIn("cholmod counts differ from the scalapack counts", text)
        self.assertIn("A missing build root", text)
        self.assertIn("=libgpr_canonical_tiles=", text)
        self.assertIn("=scripts/hide-eigen-instantiations.map=", text)
        self.assertIn(
            "runs both\ntests and =test_gp_neb_eigen_interposition=",
            text,
        )

    def test_correctness_workflow_builds_and_runs_the_interposition_check(self):
        text = (ROOT / ".github" / "workflows" / "correctness.yml").read_text(
            encoding="utf-8"
        )
        self.assertIn("tests/test_capi_gp_neb_vectorized_eigen", text)
        self.assertIn(
            "test_capi_gp_neb test_fortran_gp_neb test_gp_neb_eigen_interposition",
            text,
        )


class BuildRootDiscoveryTest(unittest.TestCase):
    def setUp(self):
        self._saved = {
            key: os.environ.pop(key, None)
            for key in ("GPR_TEST_BUILD_ROOT", "MESON_BUILD_ROOT")
        }

    def tearDown(self):
        for key, value in self._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_no_candidate_fails_and_names_the_introspect(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AssertionError) as caught:
                resolve_build_root(Path(tmp))
        message = str(caught.exception)
        self.assertIn("meson-info/intro-tests.json", message)
        self.assertIn("GPR_TEST_BUILD_ROOT", message)

    def test_two_candidates_are_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("bld", "build"):
                intro = root / name / "meson-info"
                intro.mkdir(parents=True)
                (intro / "intro-tests.json").write_text("[]", encoding="utf-8")
            with self.assertRaises(AssertionError) as caught:
                resolve_build_root(root)
        message = str(caught.exception)
        self.assertIn("Several GP-NEB build roots", message)
        self.assertIn(str(root / "bld"), message)
        self.assertIn(str(root / "build"), message)

    def test_one_candidate_is_the_build_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intro = root / "build-candidate" / "meson-info"
            intro.mkdir(parents=True)
            (intro / "intro-tests.json").write_text("[]", encoding="utf-8")
            self.assertEqual(resolve_build_root(root), root / "build-candidate")

    def test_explicit_root_without_introspect_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["GPR_TEST_BUILD_ROOT"] = tmp
            with self.assertRaises(AssertionError) as caught:
                resolve_build_root(Path(tmp) / "ignored")
        message = str(caught.exception)
        self.assertIn(f"GPR_TEST_BUILD_ROOT={tmp}", message)
        self.assertIn("intro-tests.json", message)


if __name__ == "__main__":
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
        os.environ["GPR_TEST_BUILD_ROOT"] = sys.argv.pop(1)
    unittest.main()
