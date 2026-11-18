"""Source distributions select their Cargo cache for every Rust subproject."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class CargoCacheTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="cargo cache ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        scripts = self.root / "scripts"
        scripts.mkdir()
        self.wrapper = scripts / "cargo_with_cache.sh"
        shutil.copyfile(ROOT / "scripts/cargo_with_cache.sh", self.wrapper)
        self.binary = self.root / "bin"
        self.binary.mkdir()
        self.cargo = self.binary / "cargo"
        self.cargo.write_text('#!/bin/sh\nprintf "%s\\n" "${CARGO_HOME-}" "$@"\n')
        self.cargo.chmod(0o700)
        self.env = os.environ | {
            "PATH": str(self.binary) + os.pathsep + os.environ["PATH"],
            "CARGO_HOME": str(self.root / "external-cache"),
        }

    def run_wrapper(self, *args):
        return subprocess.run(
            ["sh", str(self.wrapper), *args],
            cwd=self.binary,
            env=self.env,
            capture_output=True,
            text=True,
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


if __name__ == "__main__":
    unittest.main()
