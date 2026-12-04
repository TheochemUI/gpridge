import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def load_checker():
    spec = importlib.util.spec_from_file_location(
        "check_version_sot", SCRIPTS / "check_version_sot.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    original = sys.path[:]
    try:
        sys.path.insert(0, str(SCRIPTS))
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = original
    return module


class NativePackageVersionsTest(unittest.TestCase):
    def setUp(self):
        self.checker = load_checker()
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.root_patch = patch.object(self.checker, "ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)

    def write_versions(self, version):
        for name in self.checker.NATIVE_VERSION_FIELDS:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if name.endswith("Cargo.lock"):
                text = (
                    '[[package]]\nname = "dependency"\nversion = "9.8.7"\n\n'
                    f'[[package]]\nname = "gpridge-sys"\nversion = "{version}"\n'
                )
            elif name.endswith("DESCRIPTION"):
                text = f"Package: gpridge\nVersion: {version}\nLicense: MIT\n"
            elif name.endswith("recipe.yaml"):
                text = f'context:\n  name: gpridge\n  version: "{version}"\n'
            else:
                text = f'name = "package"\nversion = "{version}"\n'
            path.write_text(text)

    def test_all_native_records_match_the_project_version(self):
        self.write_versions("2.3.4")
        self.assertEqual(self.checker.native_package_errors("2.3.4"), [])

    def test_every_stale_record_is_reported_without_writing(self):
        self.write_versions("1.2.3")
        errors = self.checker.native_package_errors("2.3.4")
        self.assertEqual(len(errors), len(self.checker.NATIVE_VERSION_FIELDS))
        for name in self.checker.NATIVE_VERSION_FIELDS:
            self.assertTrue(any(error.startswith(name + ":") for error in errors))
        self.assertIn('version = "1.2.3"', (self.root / "fpm.toml").read_text())

    def test_write_updates_owned_fields_and_retains_dependency_versions(self):
        self.write_versions("1.2.3")
        self.assertEqual(self.checker.native_package_errors("2.3.4", write=True), [])
        self.assertEqual(self.checker.native_package_errors("2.3.4"), [])
        lock = (self.root / "rust/gpridge-sys/Cargo.lock").read_text()
        self.assertIn('name = "dependency"\nversion = "9.8.7"', lock)
        self.assertIn('name = "gpridge-sys"\nversion = "2.3.4"', lock)

    def test_missing_package_record_fails(self):
        self.write_versions("2.3.4")
        (self.root / "fpm.toml").unlink()
        self.assertEqual(
            self.checker.native_package_errors("2.3.4"),
            ["fpm.toml: native package version file is missing"],
        )

    def test_duplicate_version_fields_fail_without_rewriting(self):
        self.write_versions("1.2.3")
        path = self.root / "fpm.toml"
        text = path.read_text() + 'version = "4.5.6"\n'
        path.write_text(text)
        errors = self.checker.native_package_errors("2.3.4", write=True)
        self.assertEqual(
            errors, ["fpm.toml: expected one package version field, found 2"]
        )
        self.assertEqual(path.read_text(), text)

    def test_only_the_owned_version_line_is_exempt_from_stray_copies(self):
        path = self.root / "fpm.toml"
        self.assertTrue(self.checker.allowed_line(path, 'version = "2.3.4"', "2.3.4"))
        self.assertFalse(
            self.checker.allowed_line(path, '# version = "2.3.4"', "2.3.4")
        )
        self.assertFalse(self.checker.allowed_line(path, 'version = "1.2.3"', "2.3.4"))

    def test_dependency_versions_do_not_hide_project_versions_in_docs(self):
        version = "2.3.4"
        docs = self.root / "docs/model.org"
        lake = self.root / "proofs/lean/lake-manifest.json"
        inputs = {
            docs: f"PET-MAD v{version}.\n",
            lake: f'{{"version": "{version}"}}',
            self.root / "bench_data/baker/manifest.json": (
                f'      "pet_mad_version": "v{version}",\n'
                '      "checkpoint_url": "https://huggingface.co/lab-cosmo/pet-mad/'
                f'resolve/v{version}/models/pet-mad-v{version}.ckpt",\n'
            ),
        }
        self.assertEqual(self.checker.stray_copies(inputs, version), [])
        inputs[docs] = f"PET-MAD v{version} with GPRidge v{version}.\n"
        self.assertEqual(
            self.checker.stray_copies(inputs, version),
            [f"docs/model.org:1: PET-MAD v{version} with GPRidge v{version}."],
        )

    def test_codemeta_version_is_checked_and_exempt_only_on_version_line(self):
        codemeta = self.root / "codemeta.json"
        with patch.object(self.checker, "CODEMETA", codemeta):
            self.assertEqual(
                self.checker.codemeta_errors("2.3.4"), ["codemeta.json: missing file"]
            )
            codemeta.write_text('{\n  "version": "1.2.3"\n}\n')
            self.assertEqual(
                self.checker.codemeta_errors("2.3.4"),
                ["codemeta.json: version '1.2.3', meson.build has '2.3.4'"],
            )
            codemeta.write_text('{\n  "version": "2.3.4"\n}\n')
            self.assertEqual(self.checker.codemeta_errors("2.3.4"), [])
        self.assertTrue(
            self.checker.allowed_line(codemeta, '  "version": "2.3.4",', "2.3.4")
        )
        self.assertFalse(
            self.checker.allowed_line(codemeta, '  "name": "2.3.4",', "2.3.4")
        )


if __name__ == "__main__":
    unittest.main()
