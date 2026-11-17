# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Particle masses are converted from OpenMM quantities to atomic mass units."""

from types import SimpleNamespace
import unittest

import numpy as np

from gpr_optim.integrations.openmm_oracle import _ContextReader


class Mass:
    def __init__(self, value, unit):
        self.value = value
        self.unit = unit

    def value_in_unit(self, unit):
        if unit is not self.unit:
            raise ValueError("Expected a mass unit")
        return self.value

    def __float__(self):
        raise TypeError("A dimensional quantity needs an explicit unit")


class OpenMMMassUnitsTest(unittest.TestCase):
    def reader(self, masses, units):
        system = SimpleNamespace(
            getNumParticles=lambda: len(masses),
            getParticleMass=lambda index: masses[index],
        )
        return _ContextReader(SimpleNamespace(getSystem=lambda: system), units)

    def test_quantity_masses_use_daltons_and_preserve_zero(self):
        units = SimpleNamespace(dalton=object())
        reader = self.reader([Mass(0.0, units.dalton), Mass(12.0, units.dalton)], units)
        np.testing.assert_array_equal(reader.masses_amu(), [0.0, 12.0])

    def test_reader_accepts_plain_masses_without_a_unit_module(self):
        reader = self.reader([0.0, 12.0], SimpleNamespace())
        np.testing.assert_array_equal(reader.masses_amu(), [0.0, 12.0])


if __name__ == "__main__":
    unittest.main()
