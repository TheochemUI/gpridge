# Copyright (c) gpridge developers
"""Position-independent variants of the Kokkos easyconfigs."""

import importlib.util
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
        values = evaluate(PIC.pic_variant(CORE_CUDA))
        self.assertEqual(values["versionsuffix"], "-CUDA-%(cudaver)s-pic")
        self.assertIn(("CUDA", "13.3.0", "", "SYSTEM"), values["dependencies"])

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
