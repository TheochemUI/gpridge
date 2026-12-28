#!/usr/bin/env python3
"""Check that source pruning retains inputs consumed by dependency tests."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pack_cargo_home
import vendor_sdist_deps as vendor


class DependencyTestInputs(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.sub = self.root / "subprojects"
        self.sub.mkdir()
        self.pin = self.root / "scripts" / "rust-version"
        self.pin.parent.mkdir()
        self.pin.write_bytes((vendor.ROOT / "scripts" / "rust-version").read_bytes())
        self.root_patch = patch.object(vendor, "ROOT", self.root)
        self.root_patch.start()
        self.addCleanup(self.root_patch.stop)

    def test_cargo_environment_uses_wheel_pin_unless_explicit(self):
        with patch.dict(os.environ):
            os.environ.pop("RUSTUP_TOOLCHAIN", None)
            expected = self.pin.read_text().strip()
            self.assertTrue(expected)
            self.assertEqual(vendor.cargo_env()["RUSTUP_TOOLCHAIN"], expected)
            os.environ["RUSTUP_TOOLCHAIN"] = "stable"
            self.assertEqual(vendor.cargo_env()["RUSTUP_TOOLCHAIN"], "stable")

    def write(self, relative, data=b"fixture\n"):
        path = self.sub / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def test_pruning_preserves_exact_workflow_and_schema_inputs(self):
        originals = {}
        for index, relative in enumerate(vendor.KEEP_TEST_INPUTS):
            path = self.write(relative, f"required input {index}\n".encode())
            path.chmod(0o755)
            originals[path] = (path.read_bytes(), path.stat().st_mode & 0o777)
        unused = [
            self.write("anneal/.github/ISSUE_TEMPLATE/problem.md"),
            self.write("rgpot/CppCore/tests/large-fixture.bin"),
            self.write("rgpot/CppCore/examples/demo.cpp"),
            self.write("rgpot/tests/test_binding.py"),
        ]
        vendor.prune_unneeded_trees()
        vendor.drop_cpp_test_trees()
        for path, (data, mode) in originals.items():
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(path.stat().st_mode & 0o777, mode)
        for path in unused:
            self.assertFalse(path.exists(), path)

    def test_pruning_retains_a_patched_dependency_changelog(self):
        content = b"## Changes\n\nRetain frame energies in packed writes.\n"
        changelog = self.write("readcon-core-pinned/CHANGELOG.md", content)
        notes = self.write("readcon-core-pinned/NOTES.md")
        vendor.prune_unneeded_trees()
        self.assertEqual(changelog.read_bytes(), content)
        self.assertFalse(notes.exists())

    def test_pruning_keeps_the_anneal_rustdoc_input(self):
        content = b"#+title: Anneal Rust API\n"
        api = self.write("anneal/docs/orgmode/reference/rust-api.org", content)
        unrelated = self.write("anneal/docs/orgmode/reference/other.org")
        vendor.prune_unneeded_trees()
        self.assertEqual(api.read_bytes(), content)
        self.assertFalse(unrelated.exists())

    def test_pruning_retains_files_touched_by_active_wrap_diffs(self):
        path = "docs/orgmode/howto/c-abi.org"
        content = b"patched interface description\n"
        patched = self.write(f"rgsaddle/{path}", content)
        unused = self.write("rgsaddle/docs/unused.org")
        self.write(
            "rgsaddle.wrap",
            b"[wrap-git]\ndirectory = rgsaddle\ndiff_files = rgsaddle/interface.patch\n",
        )
        self.write(
            "packagefiles/rgsaddle/interface.patch",
            (
                f"diff --git a/{path} b/{path}\n"
                f"--- a/{path}\n"
                f"+++ b/{path}\n"
                "@@ -1 +1 @@\n"
                "-original interface description\n"
                "+patched interface description\n"
            ).encode(),
        )

        vendor.prune_unneeded_trees()
        self.assertEqual(patched.read_bytes(), content)
        self.assertFalse(unused.exists())

    def test_dropping_rgpot_test_trees_keeps_the_registry_meson_reads(self):
        content = b"abi_symbols | core posix | custom |\n"
        registry = self.write("rgpot/CppCore/tests/registry.txt", content)
        fixture = self.write("rgpot/CppCore/tests/test_potential.cpp")
        vendor.drop_cpp_test_trees()
        self.assertEqual(registry.read_bytes(), content)
        self.assertFalse(fixture.exists(), fixture)

    def test_cargo_roots_include_the_rust_version_dependent_pair_list(self):
        pair_list = self.write("rgpot/CppCore/rgpot/nlist/fastnlist/Cargo.lock").parent
        self.write("rgpot/meson.build")
        self.write("rgpot/Cargo.lock")

        self.assertEqual(vendor.cargo_roots(), [pair_list])

    def test_cargo_roots_include_rgdesc_and_rgsafemath_without_tracked_lockfile(self):
        rgdesc = self.write("rgdesc/Cargo.toml").parent
        self.write("rgdesc/meson.build")
        rgsafemath = self.write("rgsafemath/Cargo.toml").parent
        self.write("rgsafemath/meson.build")

        self.assertEqual(vendor.cargo_roots(), [rgdesc, rgsafemath])

    def test_offline_cache_keeps_crates_for_configured_readcon_features(self):
        build = self.root / "wheel"
        meson_info = build / "meson-info"
        meson_info.mkdir(parents=True)
        (meson_info / "intro-buildoptions.json").write_text(
            '[{"name": "readcon-core:cargo_features", "value": "chemfiles"}]',
            encoding="utf-8",
        )
        archive = self.write("cargo-home/registry/cache/index/chemfiles-0.10.41.crate")
        unused = self.write("cargo-home/registry/cache/index/unused-1.0.0.crate")
        crate = self.sub / "readcon-core-pinned"

        def resolve(command, **kwargs):
            features = command[command.index("--features") + 1].split(",")
            packages = [
                {"id": "readcon-core", "name": "readcon-core", "version": "0.27.1"}
            ]
            deps = []
            nodes = [{"id": "readcon-core", "deps": deps}]
            if "chemfiles" in features:
                packages.append(
                    {"id": "chemfiles", "name": "chemfiles", "version": "0.10.41"}
                )
                deps.append({"pkg": "chemfiles", "dep_kinds": [{"kind": None}]})
                nodes.append({"id": "chemfiles", "deps": []})
            payload = {
                "packages": packages,
                "resolve": {"root": "readcon-core", "nodes": nodes},
            }
            return subprocess.CompletedProcess(command, 0, json.dumps(payload), "")

        with (
            patch.object(vendor, "BUILD", build),
            patch.object(vendor.subprocess, "run", side_effect=resolve),
        ):
            vendor.prune_cargo_home(self.sub / "cargo-home", [crate])

        self.assertTrue(archive.is_file())
        self.assertFalse(unused.exists())

    def test_offline_cache_drops_dev_dependencies_and_sibling_workspace_members(self):
        build = self.root / "wheel"
        meson_info = build / "meson-info"
        meson_info.mkdir(parents=True)
        (meson_info / "intro-buildoptions.json").write_text("[]", encoding="utf-8")
        kept_normal = self.write("cargo-home/registry/cache/index/rayon-1.10.0.crate")
        kept_build = self.write("cargo-home/registry/cache/index/cc-1.2.0.crate")
        dropped_dev = self.write(
            "cargo-home/registry/cache/index/criterion-0.5.1.crate"
        )
        dropped_sibling = self.write(
            "cargo-home/registry/cache/index/pyo3-0.25.0.crate"
        )
        crate = self.sub / "linkcell"

        payload = {
            "packages": [
                {"id": "linkcell", "name": "linkcell", "version": "0.8.7"},
                {"id": "linkcell-py", "name": "linkcell-py", "version": "0.8.7"},
                {"id": "rayon", "name": "rayon", "version": "1.10.0"},
                {"id": "cc", "name": "cc", "version": "1.2.0"},
                {"id": "criterion", "name": "criterion", "version": "0.5.1"},
                {"id": "pyo3", "name": "pyo3", "version": "0.25.0"},
            ],
            "workspace_members": ["linkcell", "linkcell-py"],
            "resolve": {
                "root": "linkcell",
                "nodes": [
                    {
                        "id": "linkcell",
                        "deps": [
                            {"pkg": "rayon", "dep_kinds": [{"kind": None}]},
                            {"pkg": "cc", "dep_kinds": [{"kind": "build"}]},
                            {"pkg": "criterion", "dep_kinds": [{"kind": "dev"}]},
                        ],
                    },
                    {
                        "id": "linkcell-py",
                        "deps": [{"pkg": "pyo3", "dep_kinds": [{"kind": None}]}],
                    },
                    {"id": "rayon", "deps": []},
                    {"id": "cc", "deps": []},
                    {"id": "criterion", "deps": []},
                    {"id": "pyo3", "deps": []},
                ],
            },
        }

        def resolve(command, **kwargs):
            return subprocess.CompletedProcess(command, 0, json.dumps(payload), "")

        with (
            patch.object(vendor, "BUILD", build),
            patch.object(vendor.subprocess, "run", side_effect=resolve),
        ):
            vendor.prune_cargo_home(self.sub / "cargo-home", [crate])

        self.assertTrue(kept_normal.is_file())
        self.assertTrue(kept_build.is_file())
        self.assertFalse(dropped_dev.exists())
        self.assertFalse(dropped_sibling.exists())

    def test_offline_cache_resolves_virtual_workspace_target_member(self):
        build = self.root / "wheel"
        meson_info = build / "meson-info"
        meson_info.mkdir(parents=True)
        (meson_info / "intro-buildoptions.json").write_text("[]", encoding="utf-8")
        kept_normal = self.write("cargo-home/registry/cache/index/rgconf-0.6.0.crate")
        kept_build = self.write("cargo-home/registry/cache/index/capnpc-0.20.0.crate")
        dropped_dev = self.write("cargo-home/registry/cache/index/approx-0.5.1.crate")
        dropped_unused = self.write(
            "cargo-home/registry/cache/index/metatensor-0.1.0.crate"
        )
        crate = self.sub / "rgdesc"

        payload = {
            "packages": [
                {"id": "rgdesc-capi", "name": "rgdesc-capi", "version": "0.3.1"},
                {
                    "id": "rgdesc-metatensor",
                    "name": "rgdesc-metatensor",
                    "version": "0.3.1",
                },
                {"id": "rgconf", "name": "rgconf", "version": "0.6.0"},
                {"id": "capnpc", "name": "capnpc", "version": "0.20.0"},
                {"id": "approx", "name": "approx", "version": "0.5.1"},
                {"id": "metatensor", "name": "metatensor", "version": "0.1.0"},
            ],
            "workspace_members": ["rgdesc-capi", "rgdesc-metatensor"],
            "resolve": {
                "root": None,
                "nodes": [
                    {
                        "id": "rgdesc-capi",
                        "deps": [
                            {"pkg": "rgconf", "dep_kinds": [{"kind": None}]},
                            {"pkg": "capnpc", "dep_kinds": [{"kind": "build"}]},
                            {"pkg": "approx", "dep_kinds": [{"kind": "dev"}]},
                        ],
                    },
                    {
                        "id": "rgdesc-metatensor",
                        "deps": [{"pkg": "metatensor", "dep_kinds": [{"kind": None}]}],
                    },
                    {"id": "rgconf", "deps": []},
                    {"id": "capnpc", "deps": []},
                    {"id": "approx", "deps": []},
                    {"id": "metatensor", "deps": []},
                ],
            },
        }

        def resolve(command, **kwargs):
            return subprocess.CompletedProcess(command, 0, json.dumps(payload), "")

        with (
            patch.object(vendor, "BUILD", build),
            patch.object(vendor.subprocess, "run", side_effect=resolve),
        ):
            vendor.prune_cargo_home(self.sub / "cargo-home", [crate])

        self.assertTrue(kept_normal.is_file())
        self.assertTrue(kept_build.is_file())
        self.assertFalse(dropped_dev.exists())
        self.assertFalse(dropped_unused.exists())

    def test_prepare_rgpot_for_wheels_skips_when_vesin_version_file_is_absent(self):
        self.write("rgpot/third_party/vesin/VESIN_VERSION", b"0.3.7\n")
        self.write("rgpot/third_party/vesin/vesin.h", b"/* header */\n")
        meson_file = self.write(
            "rgpot/meson.build",
            b"vesin_inc = include_directories('third_party/vesin')\n",
        )
        vendor.prepare_rgpot_for_wheels()
        self.assertEqual(
            meson_file.read_text(encoding="utf-8"),
            "vesin_inc = include_directories('third_party/vesin')\n",
        )
        self.assertFalse((self.sub / "rgpot/third_party/vesin/include").exists())

    def test_dist_packs_cargo_inputs_without_git_repository_data(self):
        cached = (
            "registry/cache/index/chemfiles-0.10.41.crate",
            "registry/index/index/.cache/ch/em/chemfiles",
            "git-vendor/dependency-0.4.2/Cargo.toml",
            "config.toml",
        )
        generated = (
            "registry/src/index/chemfiles-0.10.41/Cargo.toml",
            "git/db/dependency/objects/pack/dependency.pack",
            "git/checkouts/dependency/revision/Cargo.toml",
        )
        for relative in (*cached, *generated):
            self.write(f"cargo-home/{relative}", relative.encode())
        dist = self.root / "dist"
        with patch.dict(
            os.environ, MESON_SOURCE_ROOT=str(self.root), MESON_DIST_ROOT=str(dist)
        ):
            pack_cargo_home.main()

        packed = dist / "subprojects" / "cargo-home"
        for relative in cached:
            self.assertEqual((packed / relative).read_bytes(), relative.encode())
        for relative in generated:
            self.assertFalse((packed / relative).exists())

    def test_matching_stamp_with_missing_test_input_refreshes_wrap(self):
        self.write(
            "anneal.wrap", b"[wrap-git]\ndirectory = anneal\nrevision = pinned\n"
        )
        checkout = self.write("anneal/.gpridge-wrap-revision", b"pinned\n").parent
        with patch.object(vendor, "remove_stale_wrap_redirects") as redirects:
            vendor.refresh_stale_wraps()
        self.assertFalse(checkout.exists())
        redirects.assert_called_once_with({"anneal"})


if __name__ == "__main__":
    unittest.main()
