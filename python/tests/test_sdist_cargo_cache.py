"""Source distributions select their Cargo cache for every Rust subproject."""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "scripts" / "cargo_with_cache.sh.in"


class CargoCacheTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cargo cache ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.binary = self.root / "configured bin"
        self.binary.mkdir()
        self.cargo = self.binary / "cargo"
        self.cargo.write_text('#!/bin/sh\nprintf "%s\\n" "${CARGO_HOME-}" "$@"\n')
        self.cargo.chmod(0o700)
        self.rustc = self.binary / "rustc"
        # A different cargo earlier on PATH than the configured one.
        decoys = self.root / "path bin"
        decoys.mkdir()
        decoy = decoys / "cargo"
        decoy.write_text("#!/bin/sh\necho decoy\nexit 3\n")
        decoy.chmod(0o700)
        self.wrapper = self.configure(self.cargo)
        self.env = os.environ | {
            "PATH": str(decoys) + os.pathsep + os.environ["PATH"],
            "CARGO_HOME": str(self.root / "external-cache"),
            "RUSTC": str(decoys / "rustc"),
        }

    def configure(self, cargo):
        """The wrapper as Meson's configure_file writes it."""
        wrapper = self.root / "build" / "cargo_with_cache.sh"
        wrapper.parent.mkdir(exist_ok=True)
        text = TEMPLATE.read_text(encoding="utf-8")
        for name, value in (
            ("CARGO", cargo),
            ("RUSTC", self.rustc),
            ("SOURCE_ROOT", self.root),
        ):
            text = text.replace(f"@{name}@", str(value))
        wrapper.write_text(text)
        shutil.copymode(TEMPLATE, wrapper)
        return wrapper

    def run_wrapper(self, *args):
        return subprocess.run(
            [str(self.wrapper), *args],
            cwd=self.root,
            env=self.env,
            capture_output=True,
            text=True,
        )

    def test_template_has_no_other_substitutions(self):
        text = TEMPLATE.read_text(encoding="utf-8")
        self.assertEqual(
            sorted(set(re.findall(r"@([A-Z_]+)@", text))),
            ["CARGO", "RUSTC", "SOURCE_ROOT"],
        )

    def test_packaged_cache_overrides_an_external_cache(self):
        cache = self.root / "subprojects" / "cargo-home"
        cache.mkdir(parents=True)
        result = self.run_wrapper("rustc", "--manifest-path", "crate path/Cargo.toml")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(),
            [str(cache), "rustc", "--manifest-path", "crate path/Cargo.toml"],
        )

    def test_checkout_without_cache_preserves_the_external_cache(self):
        result = self.run_wrapper("--version")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.splitlines(), [self.env["CARGO_HOME"], "--version"]
        )

    def test_checkout_without_cache_preserves_an_unset_home(self):
        del self.env["CARGO_HOME"]
        result = self.run_wrapper("--version")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["", "--version"])

    def test_cargo_failure_is_forwarded(self):
        self.cargo.write_text("#!/bin/sh\nexit 7\n")
        result = self.run_wrapper("rustc")
        self.assertEqual(result.returncode, 7)

    def test_the_configured_cargo_runs_not_the_one_on_path(self):
        result = self.run_wrapper("--version")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("decoy", result.stdout)

    def test_cargo_runs_the_configured_rustc_not_the_environment_one(self):
        self.cargo.write_text('#!/bin/sh\nprintf "%s\\n" "$RUSTC"\n')
        result = self.run_wrapper("build")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [str(self.rustc)])

    def test_a_missing_configured_cargo_fails_without_a_fallback(self):
        self.wrapper = self.configure(self.root / "removed" / "cargo")
        result = self.run_wrapper("--version")
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("decoy", result.stdout)
        self.assertIn("removed/cargo", result.stderr)


if __name__ == "__main__":
    unittest.main()
