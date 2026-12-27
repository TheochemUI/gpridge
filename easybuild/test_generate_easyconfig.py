# Copyright (c) gpridge developers
"""Source provenance and native recipe generation reject mismatched inputs."""

import importlib.util
import io
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "generate_easyconfig", Path(__file__).with_name("generate_easyconfig.py")
)
GEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GEN)


class TaggedSourceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.archive = Path(self.temp.name) / "gpridge-v1.2.3.tar.gz"
        self.files = {
            "meson.build": b"project('gpridge', 'cpp',\n    version: '1.2.3',\n)\n",
            "gpr/kernel.cpp": b"int kernel() { return 3; }\n",
        }
        self.tree = {
            name: (
                "100644",
                subprocess.check_output(["git", "hash-object", "--stdin"], input=data)
                .decode()
                .strip(),
            )
            for name, data in self.files.items()
        }

    def write_archive(self, files=None, extra=None):
        with tarfile.open(self.archive, "w:gz") as stream:
            for name, data in (self.files if files is None else files).items():
                entry = tarfile.TarInfo("gpridge-source/" + name)
                entry.mode = 0o644
                entry.size = len(data)
                stream.addfile(entry, io.BytesIO(data))
            if extra is not None:
                stream.addfile(extra)

    def test_complete_tag_tree_matches(self):
        self.write_archive()
        self.assertEqual(GEN.verify_archive(self.archive, self.tree, "sha1"), "1.2.3")

    def test_changed_kernel_is_rejected_even_when_version_matches(self):
        self.write_archive(
            dict(self.files, **{"gpr/kernel.cpp": b"int kernel() { return 4; }\n"})
        )
        with self.assertRaisesRegex(ValueError, "differs from tag: gpr/kernel.cpp"):
            GEN.verify_archive(self.archive, self.tree, "sha1")

    def test_missing_source_is_rejected(self):
        self.write_archive({"meson.build": self.files["meson.build"]})
        with self.assertRaisesRegex(ValueError, "omits tracked source"):
            GEN.verify_archive(self.archive, self.tree, "sha1")

    def test_untracked_member_is_rejected(self):
        self.write_archive(dict(self.files, extra=b"untracked"))
        with self.assertRaisesRegex(ValueError, "untracked archive member"):
            GEN.verify_archive(self.archive, self.tree, "sha1")

    def test_duplicate_member_is_rejected(self):
        self.write_archive(extra=tarfile.TarInfo("gpridge-source/meson.build"))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            GEN.verify_archive(self.archive, self.tree, "sha1")

    def test_parent_traversal_is_rejected(self):
        self.write_archive(extra=tarfile.TarInfo("gpridge-source/../outside"))
        with self.assertRaisesRegex(ValueError, "unsafe archive path"):
            GEN.verify_archive(self.archive, self.tree, "sha1")

    def test_link_containment(self):
        self.assertTrue(GEN.contained_link(Path("include/header.h"), "../gpr/header.h"))
        self.assertFalse(GEN.contained_link(Path("include/header.h"), "../../outside"))
        self.assertFalse(GEN.contained_link(Path("include/header.h"), "/outside"))

    def test_existing_different_output_is_preserved(self):
        output = Path(self.temp.name) / "recipe.eb"
        output.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            GEN.write_new(output, b"replace")
        self.assertEqual(output.read_bytes(), b"keep")


class NativeRecipeTest(unittest.TestCase):
    def recipe(self, backend, cuda=None):
        result = {"SYSTEM": {"name": "system", "version": "system"}}
        exec(
            GEN.render_recipe(
                "v1.2.3",
                "gpridge-v1.2.3.tar.gz",
                "a" * 64,
                backend,
                cuda=cuda,
            ),
            result,
        )
        return result

    def test_each_phase_uses_the_owned_cargo_home(self):
        recipe = self.recipe("eigen")
        for phase in ("preconfigopts", "prebuildopts", "pretestopts", "preinstallopts"):
            with self.subTest(phase=phase):
                self.assertIn("unset CONDA_PREFIX", recipe[phase])
                self.assertIn('CARGO_HOME="%(builddir)s/cargo-home"', recipe[phase])
                subprocess.run(
                    ["bash", "-n", "-c", recipe[phase] + " true"], check=True
                )

    def test_native_tests_and_rpath_checks_are_enabled(self):
        recipe = self.recipe("eigen")
        self.assertEqual(
            recipe["runtest"],
            "meson test --no-rebuild --print-errorlogs --num-processes=4",
        )
        self.assertIn("-Dwith_tests=true", recipe["configopts"])
        self.assertIn("-Duse_openblas=false", recipe["configopts"])
        self.assertNotIn("rpath", recipe)
        self.assertNotIn("check_readelf_rpath", recipe)
        self.assertIn("--no-run", recipe["local_rust_prebuild"])
        self.assertIn("--locked", recipe["local_rust_prebuild"])
        for phase in ("prebuildopts", "preinstallopts"):
            self.assertIn("GPRIDGE_PRESERVE_EXTERNAL_RPATH=1", recipe[phase])

    def test_rust_prebuild_locks_each_cargo_test_once(self):
        import json
        import os
        import tempfile
        from unittest import mock

        recipe = self.recipe("eigen")
        tests = [
            {"cmd": ["/bin/cargo", "test", "--locked", "--manifest-path", "a"]},
            {"cmd": ["/bin/cargo", "test", "--manifest-path", "b"]},
            {"cmd": ["/bin/test_gpr"]},
        ]
        previous = os.getcwd()
        with tempfile.TemporaryDirectory() as directory:
            os.mkdir(os.path.join(directory, "meson-info"))
            with open(
                os.path.join(directory, "meson-info", "intro-tests.json"), "w"
            ) as stream:
                json.dump(tests, stream)
            os.chdir(directory)
            try:
                with mock.patch("subprocess.run") as run:
                    exec(recipe["local_rust_prebuild"], {})
            finally:
                os.chdir(previous)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(len(commands), 2)
        for command in commands:
            self.assertEqual(command.count("--locked"), 1)
            self.assertEqual(command[1:3], ["test", "--no-run"])

    def test_distributed_recipe_selects_mpi(self):
        recipe = self.recipe("scalapack")
        self.assertIn("-Dlinalg_backend=scalapack", recipe["configopts"])
        self.assertIn("-Duse_mpi=true", recipe["configopts"])
        self.assertEqual(recipe["versionsuffix"], "-scalapack")
        self.assertNotIn("check_readelf_rpath", recipe)
        for phase in ("preconfigopts", "prebuildopts", "preinstallopts", "pretestopts"):
            self.assertIn(GEN.MPI_LINK, recipe[phase])
        self.assertNotIn("OMPI_LDFLAGS", self.recipe("eigen")["preconfigopts"])

    def test_openmpi_keeps_module_paths_and_site_flags(self):
        wrapper = """set -euo pipefail
export EBROOTOPENMPI=/opt/mpi
unset OMPI_LDFLAGS
mpicc() {
    test "$1" = --showme:link
    echo "${OMPI_LDFLAGS:-${LINK}} -lmpi"
}
"""
        for flag in ("--enable-new-dtags", "--disable-new-dtags"):
            link = "-L/opt/mpi/lib -Wl,-rpath,/opt/mpi/lib -pthread -Wl," + flag
            result = subprocess.check_output(
                ["bash", "-c", wrapper + GEN.MPI_LINK + "mpicc --showme:link"],
                env={"LINK": link},
                text=True,
            )
            self.assertEqual(
                result.strip(), link.replace("--enable-", "--disable-") + " -lmpi"
            )

    def test_backend_selection_accepts_mixed_case(self):
        for mixed in ("ScaLAPACK", "Scalapack", "SCALAPACK"):
            recipe = self.recipe(mixed)
            self.assertIn("-Dlinalg_backend=scalapack", recipe["configopts"])
            self.assertIn("-Duse_mpi=true", recipe["configopts"])
            self.assertEqual(recipe["versionsuffix"], "-scalapack")

    def test_every_backend_renders_valid_recipe_and_shell_hooks(self):
        cases = (
            ("eigen", None, "", "false"),
            ("scalapack", None, "-scalapack", "true"),
            ("cusolver", None, "-CUDA-12.9.1", "false"),
            ("cusolver", "13.3.0", "-CUDA-13.3.0", "false"),
            ("kokkos", None, "-kokkos", "false"),
            ("kokkos", "13.3.0", "-kokkos-CUDA-13.3.0", "false"),
        )
        for backend, cuda, suffix, mpi in cases:
            with self.subTest(backend=backend, cuda=cuda):
                recipe = self.recipe(backend, cuda)
                self.assertIn(f"-Dlinalg_backend={backend}", recipe["configopts"])
                self.assertIn(f"-Duse_mpi={mpi}", recipe["configopts"])
                self.assertEqual(recipe["versionsuffix"], suffix)
                for hook in (
                    "preconfigopts",
                    "prebuildopts",
                    "pretestopts",
                    "preinstallopts",
                ):
                    text = recipe[hook] % {"builddir": "/tmp/build"}
                    result = subprocess.run(
                        ["bash", "-n"],
                        input=text + "\ntrue\n",
                        text=True,
                        capture_output=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)

    def test_unsupported_backend_names_valid_choices(self):
        with self.assertRaisesRegex(ValueError, "scalapack"):
            GEN.render_recipe("v1.2.3", "release.tar.gz", "a" * 64, "blas")

    def test_archive_basename_cannot_inject_code(self):
        with self.assertRaisesRegex(ValueError, "basename"):
            GEN.render_recipe("v1.2.3", "source'; exit.tar.gz", "a" * 64, "eigen")


class UmaRecipeTest(unittest.TestCase):
    def values(self, **kwargs):
        text = GEN.render_recipe("v1.2.3", "release.tar.gz", "a" * 64, **kwargs)
        scope = {"SYSTEM": {"name": "system", "version": "system"}}
        exec(compile(text, "generated.eb", "exec"), scope)
        return scope

    def test_uma_adds_libtorch_capnproto_and_the_options(self):
        plain = self.values(backend="eigen")
        uma = self.values(backend="eigen", uma="cpu")
        self.assertEqual(uma["versionsuffix"], plain["versionsuffix"] + "-uma")
        self.assertIn(("libtorch", "2.8.0", "-cpu", uma["SYSTEM"]), uma["dependencies"])
        self.assertIn(("CapnProto", "1.4.0"), uma["dependencies"])
        self.assertIn("-Duse_rgpot_uma=true", uma["configopts"])
        self.assertIn("-Duse_capnp=true", uma["configopts"])
        self.assertNotIn("-Duse_rgpot_uma", plain["configopts"])

    def test_device_oracle_names_its_libtorch_variant(self):
        uma = self.values(backend="kokkos", cuda="13.3.0", uma="cu128")
        self.assertTrue(uma["versionsuffix"].endswith("-uma-cu128"))
        self.assertIn(
            ("libtorch", "2.8.0", "-cu128", uma["SYSTEM"]), uma["dependencies"]
        )
        with self.assertRaises(ValueError):
            GEN.render_recipe("v1.2.3", "release.tar.gz", "a" * 64, "eigen", uma="gpu")

    def test_stack_pytorch_module_supplies_torch(self):
        uma = self.values(backend="kokkos", cuda="13.3.0", uma="pytorch")
        self.assertTrue(uma["versionsuffix"].endswith("-CUDA-13.3.0-uma"))
        self.assertIn(("PyTorch", "2.10.0", "-CUDA-13.3.0"), uma["dependencies"])
        self.assertFalse(any(d[0] == "libtorch" for d in uma["dependencies"]))
        for phase in ("preconfigopts", "prebuildopts", "pretestopts", "preinstallopts"):
            self.assertIn("RGPOT_TORCH_ROOT", uma[phase])
        self.assertNotIn("%", uma["local_uma_torch"])
        host = self.values(backend="eigen", uma="pytorch")
        self.assertIn(("PyTorch", "2.10.0", ""), host["dependencies"])

    def test_dependency_recipes_render_and_evaluate(self):
        import uma_dependencies as deps

        torch = {"SYSTEM": "SYSTEM"}
        exec(compile(deps.libtorch_recipe("cpu"), "libtorch.eb", "exec"), torch)
        self.assertEqual(torch["easyblock"], "Tarball")
        self.assertEqual(torch["versionsuffix"], "-cpu")
        self.assertEqual(torch["modextravars"], {"RGPOT_TORCH_ROOT": "%(installdir)s"})
        self.assertIn("%2Bcpu.zip", torch["sources"][0]["download_filename"])
        with self.assertRaises(ValueError):
            deps.libtorch_recipe("cu118")  # no checksum on record
        device = {"SYSTEM": "SYSTEM"}
        exec(compile(deps.libtorch_recipe("cu128"), "libtorch.eb", "exec"), device)
        self.assertEqual(device["versionsuffix"], "-cu128")
        capnp = {"SHLIB_EXT": "so"}
        exec(compile(deps.capnproto_recipe(), "capnp.eb", "exec"), capnp)
        self.assertEqual(capnp["toolchain"], {"name": "GCCcore", "version": "15.2.0"})


if __name__ == "__main__":
    unittest.main()
