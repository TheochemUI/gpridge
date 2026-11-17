# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""A PLUMED kernel is owned from construction through successful wrapping."""

import unittest

from gpr_optim.integrations import GeometryError, PlumedBias
from gpr_optim.integrations.examples.harmonic_oracle import build_oracle


class Kernel:
    def __init__(self, fail_on=None):
        self.fail_on = fail_on
        self.finalized = 0

    def cmd(self, name, value=None):
        if name == self.fail_on:
            raise RuntimeError("Kernel initialization failed")

    def finalize(self):
        self.finalized += 1


class Module:
    def __init__(self, fail_on=None):
        self.kernel = Kernel(fail_on)
        self.created = 0

    def Plumed(self):
        self.created += 1
        return self.kernel


class RejectingBias(PlumedBias):
    def __init__(self, *args, **kwargs):
        raise RuntimeError("Bias construction failed")


class PlumedLifetimeTest(unittest.TestCase):
    def construct(self, module, inner, *, cls=PlumedBias, masses=(1.0, 1.0)):
        return cls.from_input(
            inner,
            ["d: DISTANCE ATOMS=1,2"],
            masses_amu=masses,
            timestep_ps=0.001,
            kT_eV=0.0,
            plumed_module=module,
        )

    def test_nonfinite_masses_fail_before_creating_a_kernel(self):
        module = Module()
        with build_oracle() as inner:
            with self.assertRaises(GeometryError):
                self.construct(module, inner, masses=(float("nan"), 1.0))
            self.assertEqual(module.created, 0)
            self.assertEqual(module.kernel.finalized, 0)
            self.assertEqual(
                inner.evaluate(inner.reference_positions_A).energy_eV, 0.0625
            )

    def test_initialization_failure_finalizes_the_owned_kernel_once(self):
        module = Module("readInputLine")
        with build_oracle() as inner:
            with self.assertRaisesRegex(RuntimeError, "Kernel initialization failed"):
                self.construct(module, inner)
            self.assertEqual(module.created, 1)
            self.assertEqual(module.kernel.finalized, 1)
            self.assertEqual(
                inner.evaluate(inner.reference_positions_A).energy_eV, 0.0625
            )

    def test_wrapper_failure_finalizes_the_owned_kernel_once(self):
        module = Module()
        with build_oracle() as inner:
            with self.assertRaisesRegex(RuntimeError, "Bias construction failed"):
                self.construct(module, inner, cls=RejectingBias)
            self.assertEqual(module.created, 1)
            self.assertEqual(module.kernel.finalized, 1)
            self.assertEqual(
                inner.evaluate(inner.reference_positions_A).energy_eV, 0.0625
            )


if __name__ == "__main__":
    unittest.main()
