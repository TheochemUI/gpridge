# SPDX-License-Identifier: MIT
# Copyright (c) 2022 Theochem @ Haskoli Islands
# See LICENSE for details.

"""Tests for GPRCalculator."""

import numpy as np
import pytest


class TestGPRCalculator:
    @pytest.fixture
    def simple_system(self):
        ase = pytest.importorskip("ase")
        from ase.calculators.emt import EMT
        from ase import Atoms

        atoms = Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]])
        atoms.calc = EMT()
        return atoms

    def test_instantiation(self):
        ase = pytest.importorskip("ase")
        from ase.calculators.emt import EMT
        from gpr_optim import GPRCalculator

        calc = GPRCalculator(inner_calc=EMT())
        assert calc.total_inner_calls == 0
        assert calc.total_gpr_calls == 0

    def test_inner_calls_counted(self, simple_system):
        from gpr_optim import GPRCalculator
        from ase.calculators.emt import EMT

        calc = GPRCalculator(inner_calc=EMT(), retrain_interval=2)
        simple_system.calc = calc

        # First call always goes to inner calculator
        e1 = simple_system.get_potential_energy()
        assert calc.total_inner_calls == 1
        assert isinstance(e1, float)

    def test_forces_returned(self, simple_system):
        from gpr_optim import GPRCalculator
        from ase.calculators.emt import EMT

        calc = GPRCalculator(inner_calc=EMT(), retrain_interval=2)
        simple_system.calc = calc

        simple_system.get_potential_energy()
        f = simple_system.get_forces()
        assert f.shape == (2, 3)
        assert np.any(f != 0.0)
