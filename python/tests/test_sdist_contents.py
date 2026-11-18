"""Source archives retain build inputs without local cache metadata."""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def load_script(name):
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


packer = load_script("pack_cargo_home")
vendor = load_script("vendor_sdist_deps")


class SourceContentsTest(unittest.TestCase):
    def test_cargo_archive_keeps_build_inputs_without_local_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, dist = root / "source", root / "dist"
            cache = source / "subprojects" / "cargo-home"
            kept = [
                "registry/cache/package.crate",
                "registry/index/config.json",
                "git/db/object",
            ]
            omitted = [
                "credentials.toml",
                ".global-cache",
                ".package-cache",
                ".package-cache-mutate",
            ]
            for name in kept + omitted:
                path = cache / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
            with patch.dict(
                os.environ, MESON_SOURCE_ROOT=str(source), MESON_DIST_ROOT=str(dist)
            ):
                packer.main()
            output = dist / "subprojects" / "cargo-home"
            self.assertEqual(
                sorted(
                    str(path.relative_to(output))
                    for path in output.rglob("*")
                    if path.is_file()
                ),
                sorted(kept),
            )
            for name in kept:
                self.assertEqual(
                    (output / name).read_bytes(), (cache / name).read_bytes()
                )

    def test_plain_source_without_a_cache_needs_no_cache_copy(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with patch.dict(
                os.environ,
                MESON_SOURCE_ROOT=str(root / "source"),
                MESON_DIST_ROOT=str(root / "dist"),
            ):
                packer.main()
            self.assertFalse((root / "dist").exists())

    def test_dependency_notes_are_omitted_without_removing_licenses(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dependency = root / "subprojects" / "linkcell"
            dependency.mkdir(parents=True)
            instruction = dependency / "DEVELOPMENT.md"
            instruction.write_text("checkout documentation\n")
            license = dependency / "LICENSE.md"
            license.write_text("license text\n")
            with patch.object(vendor, "ROOT", root):
                vendor.prune_unneeded_trees()
            self.assertFalse(instruction.exists())
            self.assertEqual(license.read_text(), "license text\n")


if __name__ == "__main__":
    unittest.main()
