import importlib.util
import io
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/check_publish_artifacts.py"
SPEC = importlib.util.spec_from_file_location("check_publish_artifacts", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
CHECKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKER)


class PublishArtifactsTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def wheel(self, version="2.3.4", name="gpr_optim", suffix=""):
        path = self.root / f"gpr_optim-{version}{suffix}-py3-none-any.whl"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr(
                f"gpr_optim-{version}.dist-info/METADATA",
                f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
            )
        return path

    def source(self, version="2.3.4"):
        path = self.root / f"gpr_optim-{version}.tar.gz"
        with tarfile.open(path, "w:gz") as archive:
            payload = (
                f"Metadata-Version: 2.1\nName: gpr_optim\nVersion: {version}\n".encode()
            )
            member = tarfile.TarInfo(f"gpr_optim-{version}/PKG-INFO")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
            nested = tarfile.TarInfo("gpr_optim-2.3.4/vendor/dependency/PKG-INFO")
            nested.size = len(payload)
            archive.addfile(nested, io.BytesIO(payload))
        return path

    def test_matching_source_and_wheel_are_accepted(self):
        self.assertEqual(
            CHECKER.check_artifacts("refs/tags/v2.3.4", [self.wheel(), self.source()]),
            "2.3.4",
        )

    def test_candidate_and_branch_references_cannot_publish(self):
        wheel = self.wheel()
        for ref in ("refs/tags/v2.3.4-rc.9", "refs/heads/main", "refs/tags/vother"):
            with self.subTest(reference=ref), self.assertRaises(ValueError):
                CHECKER.check_artifacts(ref, [wheel])

    def test_mixed_versions_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "disagree with tag"):
            CHECKER.check_artifacts(
                "refs/tags/v2.3.4", [self.wheel(), self.source("2.3.5")]
            )

    def test_candidate_metadata_cannot_pass_as_a_stable_distribution(self):
        with self.assertRaisesRegex(ValueError, "disagree with tag"):
            CHECKER.check_artifacts("refs/tags/v2.3.4", [self.wheel("2.3.4rc9")])

    def test_other_projects_cannot_enter_the_upload(self):
        with self.assertRaisesRegex(ValueError, "gpr_optim distribution"):
            CHECKER.check_artifacts(
                "refs/tags/v2.3.4", [self.wheel(name="other-project")]
            )

    def test_empty_upload_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "no distributions"):
            CHECKER.check_artifacts("refs/tags/v2.3.4", [])


if __name__ == "__main__":
    unittest.main()
