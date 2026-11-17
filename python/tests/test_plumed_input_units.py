import unittest

from gpr_optim.integrations import EV_IN_KJ_PER_MOL, GeometryError, PlumedBias
from gpr_optim.integrations.examples.harmonic_oracle import build_oracle


class Kernel:
    def __init__(self):
        self.commands = []

    def cmd(self, name, value=None):
        self.commands.append((name, value))

    def finalize(self):
        pass


class Module:
    def __init__(self):
        self.kernel = Kernel()
        self.created = 0

    def Plumed(self):
        self.created += 1
        return self.kernel


class PlumedInputUnitsTest(unittest.TestCase):
    def construct(self, module, **kwargs):
        return PlumedBias.from_input(
            build_oracle(),
            ["d: DISTANCE ATOMS=1,2", "RESTRAINT ARG=d AT=1.0 KAPPA=1.0"],
            masses_amu=(1.0, 1.0),
            timestep_ps=0.0,
            kT_eV=0.0,
            plumed_module=module,
            **kwargs,
        )

    def test_host_parameters_declare_units_before_the_first_action(self):
        module = Module()
        with self.construct(module, input_units="host"):
            lines = [
                value
                for name, value in module.kernel.commands
                if name == "readInputLine"
            ]
            words = lines[0].split()
            self.assertEqual(words[0], "UNITS")
            units = dict(word.split("=") for word in words[1:])
            self.assertEqual(float(units["LENGTH"]), 0.1)
            self.assertEqual(float(units["ENERGY"]), EV_IN_KJ_PER_MOL)
            self.assertEqual(float(units["TIME"]), 1.0)
            self.assertEqual(
                lines[1:], ["d: DISTANCE ATOMS=1,2", "RESTRAINT ARG=d AT=1.0 KAPPA=1.0"]
            )

    def test_default_input_keeps_the_native_plumed_unit_convention(self):
        module = Module()
        with self.construct(module):
            lines = [
                value
                for name, value in module.kernel.commands
                if name == "readInputLine"
            ]
            self.assertEqual(
                lines, ["d: DISTANCE ATOMS=1,2", "RESTRAINT ARG=d AT=1.0 KAPPA=1.0"]
            )

    def test_invalid_input_units_fail_before_the_kernel_is_created(self):
        module = Module()
        with self.assertRaises(GeometryError):
            self.construct(module, input_units="unknown")
        self.assertEqual(module.created, 0)
