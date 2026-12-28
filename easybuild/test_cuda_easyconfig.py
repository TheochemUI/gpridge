"""Runtime CUDA dependencies in native EasyBuild recipes."""

import subprocess
import tempfile
import unittest
from pathlib import Path

from test_generate_easyconfig import GEN


class CudaRecipeTest(unittest.TestCase):
    def recipe(self, cuda=None, easyblock="MesonNinja"):
        values = {"SYSTEM": {"name": "system", "version": "system"}}
        text = GEN.render_recipe(
            "v1.2.3", "release.tar.gz", "a" * 64, "cusolver", easyblock, cuda
        )
        exec(compile(text, "generated.eb", "exec"), values)
        return values, text

    def test_runtime_backend_keeps_the_native_toolchain(self):
        values, text = self.recipe()
        self.assertEqual(values["toolchain"], {"name": "foss", "version": "2026.1"})
        self.assertEqual(values["versionsuffix"], "-CUDA-12.9.1")
        self.assertIn(("CUDA", "12.9.1", "", values["SYSTEM"]), values["dependencies"])
        self.assertIn("-Dlinalg_backend=cusolver", values["configopts"])
        self.assertIn("-Duse_mpi=false", values["configopts"])
        self.assertNotIn("nvcc", text)
        self.assertNotIn("allow-unsupported-compiler", text)

    def test_each_phase_owns_its_cuda_cache(self):
        values, _ = self.recipe()
        for phase in ("preconfigopts", "prebuildopts", "pretestopts", "preinstallopts"):
            with self.subTest(phase=phase):
                self.assertTrue(
                    values[phase].startswith(values["local_cuda_environment"])
                )
                self.assertIn(
                    'CUDA_CACHE_PATH="%(builddir)s/cuda-cache"', values[phase]
                )
                self.assertIn('CARGO_HOME="%(builddir)s/cargo-home"', values[phase])

    def test_custom_block_keeps_cuda_and_all_native_tests(self):
        values, _ = self.recipe(easyblock="EB_gpridge")
        self.assertEqual(values["easyblock"], "EB_gpridge")
        self.assertEqual(values["test_num_processes"], 4)
        self.assertIn("meson test --no-rebuild", values["runtest"])

    def test_explicit_runtime_version_is_recorded_in_recipe(self):
        for cuda in ("12.8.0", "13.3.0"):
            with self.subTest(cuda=cuda):
                values, _ = self.recipe(cuda)
                self.assertEqual(values["versionsuffix"], f"-CUDA-{cuda}")
                self.assertIn(
                    ("CUDA", cuda, "", values["SYSTEM"]), values["dependencies"]
                )

    def test_invalid_runtime_settings_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported CUDA runtime"):
            self.recipe("13.0.0")
        with self.assertRaisesRegex(ValueError, "only the cusolver and kokkos"):
            GEN.render_recipe(
                "v1.2.3", "release.tar.gz", "a" * 64, "eigen", cuda="12.9.1"
            )


class KokkosRecipeTest(unittest.TestCase):
    def recipe(self, cuda=None):
        values = {"SYSTEM": {"name": "system", "version": "system"}}
        text = GEN.render_recipe(
            "v1.2.3", "release.tar.gz", "a" * 64, "kokkos", cuda=cuda
        )
        exec(compile(text, "generated.eb", "exec"), values)
        return values

    def test_host_recipe_uses_the_matching_kokkos_pair(self):
        values = self.recipe()
        self.assertEqual(values["versionsuffix"], "-kokkos")
        self.assertIn(("Kokkos", "5.1.1", "-pic"), values["dependencies"])
        self.assertIn(("Kokkos-Kernels", "5.1.1", "-pic"), values["dependencies"])
        self.assertNotIn("check_readelf_rpath", values)
        self.assertIn("-Dlinalg_backend=kokkos", values["configopts"])
        self.assertIn("-Duse_mpi=false", values["configopts"])
        self.assertNotIn("native-file", values["configopts"])
        self.assertFalse(any(dep[0] == "CUDA" for dep in values["dependencies"]))

    def test_device_recipe_names_one_toolkit_for_every_dependency(self):
        values = self.recipe("13.3.0")
        self.assertEqual(values["versionsuffix"], "-kokkos-CUDA-13.3.0")
        self.assertIn(("CUDA", "13.3.0", "", values["SYSTEM"]), values["dependencies"])
        for name in ("Kokkos", "Kokkos-Kernels"):
            self.assertIn((name, "5.1.1", "-CUDA-13.3.0-pic"), values["dependencies"])
        self.assertIs(values["check_readelf_rpath"], False)

    def test_device_recipe_writes_the_native_file_it_configures_with(self):
        values = self.recipe("13.3.0")
        with tempfile.TemporaryDirectory() as build:
            # EasyBuild fills its own templates and leaves every other
            # percent sign as written, so the commands may carry none.
            def filled(text):
                return text.replace("%(builddir)s", build)

            self.assertNotIn("%", filled(values["local_cuda_native_file"]))
            self.assertIn(
                "--native-file=" + build + "/kokkos-cuda.ini",
                filled(values["configopts"]),
            )
            fake = Path(build) / "bin"
            fake.mkdir()
            for tool in ("nvcc", "host-c++"):
                (fake / tool).write_text("#!/bin/sh\n")
                (fake / tool).chmod(0o755)
            subprocess.run(
                ["bash", "-c", filled(values["local_cuda_native_file"]) + "true"],
                check=True,
                env={"PATH": str(fake) + ":/usr/bin:/bin", "CXX": "host-c++"},
            )
            self.assertEqual(
                (Path(build) / "kokkos-cuda.ini").read_text(),
                "[binaries]\ncuda = ['{0}/nvcc', '-ccbin', '{0}/host-c++']\n".format(
                    fake
                ),
            )
        self.assertTrue(
            values["preconfigopts"].endswith(values["local_cuda_native_file"])
        )

    def test_device_recipe_refuses_a_kokkos_module_without_a_cuda_device(self):
        values = self.recipe("13.3.0")
        self.assertIn(values["local_kokkos_device_check"], values["preconfigopts"])
        for devices, status in (("OPENMP", 1), ("OPENMP;CUDA", 0), ("CUDA;SERIAL", 0)):
            with self.subTest(devices=devices), tempfile.TemporaryDirectory() as root:
                config = Path(root) / "lib64" / "cmake" / "Kokkos"
                config.mkdir(parents=True)
                (config / "KokkosConfigCommon.cmake").write_text(
                    "set(Kokkos_DEVICES " + devices + ")\n"
                )
                run = subprocess.run(
                    ["bash", "-c", values["local_kokkos_device_check"] + "true"],
                    env={"PATH": "/usr/bin:/bin", "EBROOTKOKKOS": root},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(run.returncode, status, run.stderr)
                if status:
                    self.assertIn("kokkos_pic.py --cuda-arch", run.stderr)

    def test_unsupported_toolkit_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported Kokkos CUDA toolkit"):
            self.recipe("12.9.1")

    def test_cuda_tests_drop_the_driver_stub_from_the_library_path(self):
        import subprocess

        for backend, cuda in (("kokkos", "13.3.0"), ("cusolver", "12.9.1")):
            text = GEN.render_recipe(
                "v1.2.3", "gpridge.tar.gz", "0" * 64, backend, cuda=cuda
            )
            recipe = {"SYSTEM": "SYSTEM"}
            exec(compile(text, "generated.eb", "exec"), recipe)
            driver = recipe["local_cuda_test_driver"]
            self.assertIn(driver, recipe["pretestopts"])
            self.assertNotIn("%", driver)
            path = subprocess.run(
                ["bash", "-c", driver + 'printf "%s" "$LD_LIBRARY_PATH"'],
                env={
                    "PATH": "/usr/bin:/bin",
                    "LD_LIBRARY_PATH": "/a/lib:/cuda/lib64/stubs:/b/lib64",
                },
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            self.assertEqual(path, "/a/lib:/b/lib64")

    def test_driver_paths_stay_inside_the_build_or_the_allocation(self):
        import subprocess
        import tempfile
        from pathlib import Path

        recipe = {"SYSTEM": "SYSTEM"}
        text = GEN.render_recipe(
            "v1.2.3", "gpridge.tar.gz", "0" * 64, "kokkos", cuda="13.3.0"
        )
        exec(compile(text, "generated.eb", "exec"), recipe)
        for variable in ("TMPDIR", "CUDA_CACHE_PATH"):
            with tempfile.TemporaryDirectory() as root:
                driver = Path(root, "libcuda.so.1")
                driver.touch()
                run = recipe["local_cuda_test_driver"].replace(
                    "/sbin/ldconfig -p", 'echo "libcuda.so.1 => $DRIVER"'
                )
                path = subprocess.check_output(
                    ["bash", "-eu", "-c", run + 'echo "$LD_LIBRARY_PATH"'],
                    env={
                        variable: root,
                        "DRIVER": str(driver),
                        "LD_LIBRARY_PATH": "/cuda/stubs/",
                        "PATH": "/usr/bin:/bin",
                    },
                    text=True,
                ).strip()
                self.assertEqual(Path(path).parent, Path(root))
                self.assertEqual((Path(path) / driver.name).resolve(), driver)


if __name__ == "__main__":
    unittest.main()
