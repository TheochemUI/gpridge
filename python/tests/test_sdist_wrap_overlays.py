"""The sdist keeps wrap diff_files and patch_directory overlays.

meson dist --include-subprojects archives a wrap-git pin with git archive
when meson.build is tracked. That commit does not contain diff_files or a
patch_directory, and meson does not apply a wrap to a directory that is
already present. The dist hook reapplies those overlays and lists them.
"""

import importlib.util
import io
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
HOOK = ROOT / "scripts" / "apply_wrap_overlays.py"

# Top-level overlays. Nested wraps appear only after a checkout, so the
# comparison below discovers those instead of hard-coding them.
REQUIRED = (
    "subprojects/packagefiles/core-math/PrivateLgamma.c",
    "subprojects/packagefiles/core-math/meson.build",
    "subprojects/packagefiles/gpulite/meson.build",
    "subprojects/packagefiles/highway/meson.build",
    "subprojects/packagefiles/linkcell/openmp-dependency.patch",
    "subprojects/packagefiles/minimage/install-as-subproject.patch",
    "subprojects/packagefiles/nlohmann_json/meson.build",
    "subprojects/packagefiles/readcon-core/frame-energy.patch",
    "subprojects/packagefiles/readcon-core/local-dynamic-staticlib.patch",
    "subprojects/packagefiles/readcon-db/local-dynamic-staticlib.patch",
    "subprojects/packagefiles/rgpot/fastnlist-local-runtime.patch",
    "subprojects/packagefiles/rgsaddle-headers/meson.build",
)


def load_hook():
    if not HOOK.is_file():
        raise AssertionError(
            "scripts/apply_wrap_overlays.py is missing, so a git archive "
            "of linkcell drops diff_files and linkcell:use_openmp"
        )
    spec = importlib.util.spec_from_file_location("apply_wrap_overlays", HOOK)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def discovered_overlays(root):
    """Parse wraps the same way a reviewer would, independent of the hook."""
    sub = root / "subprojects"
    wraps = sorted(sub.glob("*.wrap"))
    for child in sorted(path for path in sub.iterdir() if path.is_dir()):
        nested = child / "subprojects"
        if nested.is_dir():
            wraps.extend(sorted(nested.glob("*.wrap")))
    found = []
    for wrap in wraps:
        kind = ""
        values = {}
        in_wrap = False
        for raw in wrap.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("[") and line.endswith("]"):
                name = line[1:-1].strip()
                if not kind:
                    kind = name
                    in_wrap = name.startswith("wrap-")
                else:
                    in_wrap = False
                continue
            if in_wrap and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
        if not kind.startswith("wrap-") or kind == "wrap-redirect":
            continue
        packagefiles = wrap.parent / "packagefiles"
        for name in values.get("diff_files", "").split(","):
            name = name.strip()
            if name:
                found.append((packagefiles / name).relative_to(root).as_posix())
        patch_directory = values.get("patch_directory", "").strip()
        if patch_directory:
            overlay = packagefiles / patch_directory
            for path in sorted(item for item in overlay.rglob("*") if item.is_file()):
                found.append(path.relative_to(root).as_posix())
    return found


class SdistWrapOverlayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.hook = load_hook()

    def test_dist_hook_is_registered(self):
        text = (ROOT / "meson.build").read_text(encoding="utf-8")
        self.assertIn(
            "meson.add_dist_script('scripts/apply_wrap_overlays.py')",
            text,
        )

    def test_manifest_lists_every_diff_file_and_packagefile(self):
        entries = self.hook.manifest_entries(ROOT)
        self.assertEqual(entries, sorted(set(entries)))
        for path in REQUIRED:
            self.assertIn(path, entries)
            self.assertTrue((ROOT / path).is_file(), path)
        self.assertEqual(set(entries), set(discovered_overlays(ROOT)))

    def test_git_archive_layout_regains_diff_and_patch_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sub = root / "subprojects"
            widget = sub / "widget"
            widget.mkdir(parents=True)
            (widget / "meson_options.txt").write_text(
                "option('with_tests', type: 'boolean', value: false)\n",
                encoding="utf-8",
            )
            (sub / "widget.wrap").write_text(
                "[wrap-git]\n"
                "url = https://example.invalid/widget.git\n"
                "revision = abc\n"
                "diff_files = widget/add-option.patch\n",
                encoding="utf-8",
            )
            patch = sub / "packagefiles" / "widget" / "add-option.patch"
            patch.parent.mkdir(parents=True)
            patch.write_text(
                "--- a/meson_options.txt\n"
                "+++ b/meson_options.txt\n"
                "@@ -1,1 +1,2 @@\n"
                " option('with_tests', type: 'boolean', value: false)\n"
                "+option('use_openmp', type: 'boolean', value: true)\n",
                encoding="utf-8",
            )
            (sub / "overlay").mkdir()
            (sub / "overlay" / "README").write_text("upstream\n", encoding="utf-8")
            (sub / "overlay.wrap").write_text(
                "[wrap-git]\n"
                "directory = overlay\n"
                "url = https://example.invalid/overlay.git\n"
                "revision = def\n"
                "patch_directory = overlay\n",
                encoding="utf-8",
            )
            extra = sub / "packagefiles" / "overlay" / "meson.build"
            extra.parent.mkdir(parents=True)
            extra.write_text("project('overlay', 'c')\n", encoding="utf-8")
            (sub / "absent.wrap").write_text(
                "[wrap-git]\n"
                "directory = absent\n"
                "url = https://example.invalid/absent.git\n"
                "revision = ghi\n"
                "diff_files = absent/missing-from-archive.patch\n",
                encoding="utf-8",
            )
            absent_patch = sub / "packagefiles" / "absent" / "missing-from-archive.patch"
            absent_patch.parent.mkdir(parents=True)
            absent_patch.write_text(
                "--- a/meson.build\n+++ b/meson.build\n@@ -0,0 +1 @@\n+project('absent')\n",
                encoding="utf-8",
            )

            entries = self.hook.apply_overlays(root)
            options = (widget / "meson_options.txt").read_text(encoding="utf-8")
            self.assertIn("option('use_openmp'", options)
            self.assertEqual(
                (sub / "overlay" / "meson.build").read_text(encoding="utf-8"),
                "project('overlay', 'c')\n",
            )
            self.assertEqual(
                (sub / "overlay" / "README").read_text(encoding="utf-8"),
                "upstream\n",
            )
            self.assertFalse((sub / "absent").exists())
            for relative in (
                "subprojects/packagefiles/widget/add-option.patch",
                "subprojects/packagefiles/overlay/meson.build",
                "subprojects/packagefiles/absent/missing-from-archive.patch",
            ):
                self.assertIn(relative, entries)

            again = self.hook.apply_overlays(root)
            self.assertEqual(again, entries)
            self.assertEqual(
                (widget / "meson_options.txt").read_text(encoding="utf-8"),
                options,
            )

    def test_a_diff_that_applies_neither_way_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sub = root / "subprojects"
            (sub / "widget").mkdir(parents=True)
            (sub / "widget" / "meson_options.txt").write_text(
                "option('other', type: 'boolean', value: false)\n",
                encoding="utf-8",
            )
            (sub / "widget.wrap").write_text(
                "[wrap-git]\ndiff_files = widget/add-option.patch\n",
                encoding="utf-8",
            )
            patch = sub / "packagefiles" / "widget" / "add-option.patch"
            patch.parent.mkdir(parents=True)
            patch.write_text(
                "--- a/meson_options.txt\n"
                "+++ b/meson_options.txt\n"
                "@@ -1,1 +1,2 @@\n"
                " option('with_tests', type: 'boolean', value: false)\n"
                "+option('use_openmp', type: 'boolean', value: true)\n",
                encoding="utf-8",
            )
            with self.assertRaises(SystemExit):
                self.hook.apply_overlays(root)

    def test_wrap_directory_escape_is_rejected(self):
        patch = (
            "--- a/meson_options.txt\n"
            "+++ b/meson_options.txt\n"
            "@@ -1 +1,2 @@\n"
            " untouched\n"
            "+option('use_openmp', type: 'boolean', value: true)\n"
        )
        with tempfile.TemporaryDirectory() as temporary:
            sandbox = Path(temporary)
            outside = sandbox / "escaped"
            outside.mkdir()
            (outside / "meson_options.txt").write_text("untouched\n", encoding="utf-8")
            cases = {
                "relative": "../../escaped",
                "absolute": outside.as_posix(),
            }
            for name, directory in cases.items():
                with self.subTest(name=name):
                    root = sandbox / name
                    sub = root / "subprojects"
                    sub.mkdir(parents=True)
                    (sub / "widget.wrap").write_text(
                        "[wrap-git]\n"
                        f"directory = {directory}\n"
                        "diff_files = widget/add-option.patch\n",
                        encoding="utf-8",
                    )
                    patch_path = sub / "packagefiles" / "widget" / "add-option.patch"
                    patch_path.parent.mkdir(parents=True)
                    patch_path.write_text(patch, encoding="utf-8")
                    with self.assertRaises(SystemExit) as caught:
                        self.hook.apply_overlays(root)
                    self.assertIn("escapes the dist root", str(caught.exception))
                    self.assertEqual(
                        (outside / "meson_options.txt").read_text(encoding="utf-8"),
                        "untouched\n",
                    )

    def test_overlapping_diff_files_reapply(self):
        expected = (
            "option('with_tests', type: 'boolean', value: false)\n"
            "option('use_openmp', type: 'boolean', value: false)\n"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sub = root / "subprojects"
            widget = sub / "widget"
            widget.mkdir(parents=True)
            (widget / "meson_options.txt").write_text(
                "option('with_tests', type: 'boolean', value: false)\n",
                encoding="utf-8",
            )
            (sub / "widget.wrap").write_text(
                "[wrap-git]\n"
                "directory = widget\n"
                "diff_files = widget/a.patch, widget/b.patch\n",
                encoding="utf-8",
            )
            patches = sub / "packagefiles" / "widget"
            patches.mkdir(parents=True)
            (patches / "a.patch").write_text(
                "--- a/meson_options.txt\n"
                "+++ b/meson_options.txt\n"
                "@@ -1 +1,2 @@\n"
                " option('with_tests', type: 'boolean', value: false)\n"
                "+option('use_openmp', type: 'boolean', value: true)\n",
                encoding="utf-8",
            )
            (patches / "b.patch").write_text(
                "--- a/meson_options.txt\n"
                "+++ b/meson_options.txt\n"
                "@@ -1,2 +1,2 @@\n"
                " option('with_tests', type: 'boolean', value: false)\n"
                "-option('use_openmp', type: 'boolean', value: true)\n"
                "+option('use_openmp', type: 'boolean', value: false)\n",
                encoding="utf-8",
            )
            self.hook.apply_overlays(root)
            self.assertEqual(
                (widget / "meson_options.txt").read_text(encoding="utf-8"),
                expected,
            )
            self.hook.apply_overlays(root)
            self.assertEqual(
                (widget / "meson_options.txt").read_text(encoding="utf-8"),
                expected,
            )

    def test_checked_out_pins_match_the_shipped_overlays(self):
        linkcell = ROOT / "subprojects" / "linkcell"
        minimage = ROOT / "subprojects" / "minimage"
        gpulite = ROOT / "subprojects" / "gpulite"
        rgpot = ROOT / "subprojects" / "rgpot"
        if not any(path.exists() for path in (linkcell, minimage, gpulite, rgpot)):
            self.skipTest("wrap checkouts are not present")
        if (linkcell / ".git").exists():
            self._archive_and_apply(
                linkcell,
                "linkcell.wrap",
                "linkcell",
                "meson_options.txt",
                "option('use_openmp'",
            )
        if (minimage / ".git").exists():
            self._archive_and_apply(
                minimage,
                "minimage.wrap",
                "minimage",
                "meson.build",
                "_install = true",
            )
        if (gpulite / ".git").exists():
            self._archive_and_apply(
                gpulite,
                "gpulite.wrap",
                "gpulite",
                "meson.build",
                "project(",
            )
        if (rgpot / ".git").exists():
            self._apply_clean_file(
                rgpot,
                "rgpot.wrap",
                "rgpot",
                "scripts/build_fastnlist.py",
                "def localize_rust_runtime(",
                also=(
                    "CppCore/meson.build",
                    "CppCore/rgpot/PotentialFactory.cc",
                    "CppCore/tests/PotentialFactoryTest.cc",
                ),
            )

    def _archive_and_apply(self, checkout, wrap_name, package_name, marker_file, marker):
        # The returned root has to outlive this call. A TemporaryDirectory
        # context manager deletes the tree as the function returns.
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        archived = root / "subprojects" / checkout.name
        archived.mkdir(parents=True)
        raw = subprocess.run(
            ["git", "archive", "--format", "tar", "HEAD"],
            cwd=checkout,
            check=True,
            capture_output=True,
        )
        with tarfile.open(fileobj=io.BytesIO(raw.stdout), mode="r:") as archive:
            extract = {"filter": "data"} if sys.version_info >= (3, 12) else {}
            archive.extractall(archived, **extract)
        before = (archived / marker_file).read_text(encoding="utf-8") if (
            archived / marker_file
        ).is_file() else ""
        if checkout.name != "gpulite":
            self.assertNotIn(marker, before)
        else:
            self.assertFalse((archived / marker_file).is_file())
        shutil.copy(
            ROOT / "subprojects" / wrap_name,
            root / "subprojects" / wrap_name,
        )
        shutil.copytree(
            ROOT / "subprojects" / "packagefiles" / package_name,
            root / "subprojects" / "packagefiles" / package_name,
        )
        self.hook.apply_overlays(root)
        after = (archived / marker_file).read_text(encoding="utf-8")
        self.assertIn(marker, after)
        self.hook.apply_overlays(root)
        self.assertEqual((archived / marker_file).read_text(encoding="utf-8"), after)
        return root

    def _apply_clean_file(
        self, checkout, wrap_name, package_name, relative, marker, also=()
    ):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for path in (relative, *also):
                dest_path = root / "subprojects" / checkout.name / path
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                show = subprocess.run(
                    ["git", "show", f"HEAD:{path}"],
                    cwd=checkout,
                    check=True,
                    capture_output=True,
                )
                dest_path.write_bytes(show.stdout)
            dest = root / "subprojects" / checkout.name / relative
            self.assertNotIn(marker, dest.read_text(encoding="utf-8"))
            shutil.copy(
                ROOT / "subprojects" / wrap_name,
                root / "subprojects" / wrap_name,
            )
            shutil.copytree(
                ROOT / "subprojects" / "packagefiles" / package_name,
                root / "subprojects" / "packagefiles" / package_name,
            )
            self.hook.apply_overlays(root)
            text = dest.read_text(encoding="utf-8")
            self.assertIn(marker, text)
            self.hook.apply_overlays(root)
            self.assertEqual(dest.read_text(encoding="utf-8"), text)


if __name__ == "__main__":
    unittest.main()
