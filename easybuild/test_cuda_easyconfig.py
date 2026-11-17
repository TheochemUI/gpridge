"""Runtime CUDA dependencies in native EasyBuild recipes."""

import unittest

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
        values, _ = self.recipe("12.8.0")
        self.assertEqual(values["versionsuffix"], "-CUDA-12.8.0")
        self.assertIn(("CUDA", "12.8.0", "", values["SYSTEM"]), values["dependencies"])

    def test_invalid_runtime_settings_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported CUDA runtime"):
            self.recipe("13.0.0")
        with self.assertRaisesRegex(ValueError, "only the cusolver backend"):
            GEN.render_recipe(
                "v1.2.3", "release.tar.gz", "a" * 64, "eigen", cuda="12.9.1"
            )


if __name__ == "__main__":
    unittest.main()
