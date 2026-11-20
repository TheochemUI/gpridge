# Copyright (c) gpridge developers
"""Position-independent variants of the Kokkos easyconfigs."""

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "kokkos_pic", Path(__file__).with_name("kokkos_pic.py")
)
PIC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PIC)

CORE = """name = 'Kokkos'
version = '5.1.1'

toolchain = {'name': 'GCC', 'version': '15.2.0'}
toolchainopts = {'openmp': True}

dependencies = [
    ('hwloc', '2.13.0'),
]
"""

CORE_CUDA = CORE.replace(
    "version = '5.1.1'\n", "version = '5.1.1'\nversionsuffix = '-CUDA-%(cudaver)s'\n"
).replace("    ('hwloc'", "    ('CUDA', '13.3.0', '', SYSTEM),\n    ('hwloc'")

KERNELS = """easyblock = 'CMakeMake'

name = 'Kokkos-Kernels'
version = '5.1.1'

toolchain = {'name': 'foss', 'version': '2026.1'}

dependencies = [
    ('Kokkos', version),
]
"""

KERNELS_CUDA = """easyblock = 'CMakeMake'

name = 'Kokkos-Kernels'
version = '5.1.1'
versionsuffix = '-CUDA-%(cudaver)s'

toolchain = {'name': 'foss', 'version': '2026.1'}

dependencies = [
    ('CUDA', '13.3.0', '', SYSTEM),
    ('magma', '2.10.0', versionsuffix),
    ('Kokkos', version, versionsuffix),
]

configopts = ' '.join([
    '-DKokkosKernels_ENABLE_TPL_BLAS=ON',
    '-DKokkosKernels_ENABLE_TPL_MAGMA=ON',
])
"""


def evaluate(text):
    values = {"SYSTEM": "SYSTEM"}
    exec(compile(text, "variant.eb", "exec"), values)
    return values


class PicVariantTest(unittest.TestCase):
    def test_host_core_gains_suffix_and_option(self):
        values = evaluate(PIC.pic_variant(CORE))
        self.assertEqual(values["versionsuffix"], "-pic")
        self.assertEqual(values["toolchainopts"], {"openmp": True, "pic": True})
        self.assertEqual(values["dependencies"], [("hwloc", "2.13.0")])

    def test_device_core_keeps_its_toolkit_in_the_suffix(self):
        values = evaluate(PIC.pic_variant(CORE_CUDA, "HOPPER90"))
        self.assertEqual(values["versionsuffix"], "-CUDA-%(cudaver)s-pic")
        self.assertIn(("CUDA", "13.3.0", "", "SYSTEM"), values["dependencies"])

    def test_device_core_names_its_cuda_backend(self):
        values = evaluate(PIC.pic_variant(CORE_CUDA, "AMPERE80"))
        self.assertEqual(
            values["configopts"].split(),
            [
                "-DKokkos_ENABLE_CUDA=ON",
                "-DKokkos_ARCH_AMPERE80=ON",
                "-DKokkos_CUDA_DIR=$EBROOTCUDA",
            ],
        )

    def test_device_core_drops_the_temporary_compiler_wrapper(self):
        values = evaluate(PIC.pic_variant(CORE_CUDA, "HOPPER90"))
        (command,) = values["postinstallcmds"]
        with tempfile.TemporaryDirectory() as root:
            config = Path(root) / "lib64" / "cmake" / "Kokkos"
            config.mkdir(parents=True)
            (Path(root) / "bin").mkdir()
            wrapper = "/scratch-node/user.1/eb.x/tmp/rpath_wrappers/gxx_wrapper/g++"
            common = config / "KokkosConfigCommon.cmake"
            common.write_text(f'set(Kokkos_CXX_COMPILER "{wrapper}")\n')
            launcher = Path(root) / "bin" / "kokkos_launch_compiler"
            launcher.write_text(f"compiler={wrapper} ;other={wrapper}\n")
            subprocess.run(
                ["bash", "-c", command.replace("%(installdir)s", root)], check=True
            )
            self.assertEqual(common.read_text(), 'set(Kokkos_CXX_COMPILER "g++")\n')
            self.assertEqual(launcher.read_text(), "compiler=g++ ;other=g++\n")
        self.assertNotIn("%", command.replace("%(installdir)s", ""))

    def test_device_core_without_an_architecture_is_refused(self):
        with self.assertRaisesRegex(ValueError, "needs --cuda-arch"):
            PIC.pic_variant(CORE_CUDA)

    def test_an_architecture_is_refused_where_it_does_not_apply(self):
        for text in (CORE, KERNELS_CUDA):
            with self.subTest(text=text[:30]):
                with self.assertRaisesRegex(ValueError, "applies to a CUDA"):
                    PIC.pic_variant(text, "HOPPER90")
        with self.assertRaisesRegex(ValueError, "capitals"):
            PIC.pic_variant(CORE_CUDA, "hopper90; rm")

    def test_host_kernels_follow_the_pic_core(self):
        values = evaluate(PIC.pic_variant(KERNELS))
        self.assertEqual(values["versionsuffix"], "-pic")
        self.assertEqual(values["toolchainopts"], {"pic": True})
        self.assertEqual(values["dependencies"], [("Kokkos", "5.1.1", "-pic")])

    def test_device_kernels_keep_other_packages_on_their_installation(self):
        values = evaluate(PIC.pic_variant(KERNELS_CUDA))
        self.assertEqual(
            values["dependencies"],
            [
                ("CUDA", "13.3.0", "", "SYSTEM"),
                ("magma", "2.10.0", "-CUDA-%(cudaver)s"),
                ("Kokkos", "5.1.1", "-CUDA-%(cudaver)s-pic"),
            ],
        )

    def test_device_kernels_enable_cublas(self):
        values = evaluate(PIC.pic_variant(KERNELS_CUDA))
        self.assertEqual(
            values["configopts"].split(),
            [
                "-DKokkosKernels_ENABLE_TPL_BLAS=ON",
                "-DKokkosKernels_ENABLE_TPL_MAGMA=ON",
                "-DKokkosKernels_ENABLE_TPL_CUBLAS=ON",
            ],
        )
        self.assertNotIn("configopts", evaluate(PIC.pic_variant(KERNELS)))

    def test_a_variant_is_not_derived_twice(self):
        once = PIC.pic_variant(CORE)
        with self.assertRaisesRegex(ValueError, "already"):
            PIC.pic_variant(once)

    def test_ambiguous_recipes_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "version line"):
            PIC.pic_variant(CORE + "version = '5.1.2'\n")
        with self.assertRaisesRegex(ValueError, "toolchain line"):
            PIC.pic_variant(CORE.replace("toolchain = ", "tool_chain = "))

    def test_file_name_carries_the_suffix(self):
        self.assertEqual(
            PIC.pic_name("Kokkos-5.1.1-GCC-15.2.0-CUDA-13.3.0.eb"),
            "Kokkos-5.1.1-GCC-15.2.0-CUDA-13.3.0-pic.eb",
        )
        with self.assertRaises(ValueError):
            PIC.pic_name("Kokkos-5.1.1.txt")


if __name__ == "__main__":
    unittest.main()
