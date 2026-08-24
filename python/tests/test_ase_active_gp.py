# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Haskoli Islands
# See LICENSE for details.

"""The surrogate driven by ASE, through nothing but ASE's own interfaces.

These exercise the claim the engine exists to support: a driver that
knows only ``ase.calculators.calculator.Calculator`` gets learn-on-the-fly
without being told, and reaches the answer the inner calculator would
have given. The engine is reached through ``libgpr_engine.so`` over the
same C ABI eOn loads, so a break here is a break in the external
contract rather than in a Python convenience layer.

Point GPR_ENGINE_LIBRARY at the built library; without it these skip
rather than pass vacuously.
"""

import os

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase import Atoms  # noqa: E402
from ase.calculators.emt import EMT  # noqa: E402
from ase.optimize import BFGS  # noqa: E402

from gpr_optim.ase_active_gp import ActiveGPCalculator  # noqa: E402

pytestmark = pytest.mark.skipif(
    not os.environ.get("GPR_ENGINE_LIBRARY"),
    reason="set GPR_ENGINE_LIBRARY to the built libgpr_engine.so",
)


class CountingEMT(EMT):
    """EMT that reports how often it was actually asked, so the saving
    is measured rather than assumed."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def calculate(self, atoms=None, properties=None, system_changes=None):
        self.calls += 1
        super().calculate(atoms, properties, system_changes)


# BFGS below stops at fmax=0.01, and the forces it stops on come from
# the model. The certificate is set a little above that so a ground-truth
# call happens before the driver is allowed to claim convergence; without
# it the optimizer converges to a minimum of the surrogate that is not a
# minimum of EMT (measured: d = 2.517 A against EMT's 2.168 A).
CERTIFY = 0.05


def dimer(d=2.6):
    return Atoms("Cu2", positions=[[0.0, 0.0, 0.0], [d, 0.0, 0.0]])


def test_delegated_answer_is_the_inner_calculators_own():
    atoms = dimer()
    atoms.calc = ActiveGPCalculator(inner_calc=CountingEMT(),
                                   certify_below_force=CERTIFY)
    try:
        energy = atoms.get_potential_energy()
        forces = atoms.get_forces()
        assert atoms.calc.oracle_calls >= 1, "cold surface answered on its own"

        ref = dimer()
        ref.calc = EMT()
        assert energy == pytest.approx(ref.get_potential_energy(), abs=1e-9)
        np.testing.assert_allclose(forces, ref.get_forces(), atol=1e-9)
    finally:
        atoms.calc.close()


def test_bfgs_reaches_the_inner_calculators_minimum():
    ref = dimer()
    ref.calc = EMT()
    BFGS(ref, logfile=None).run(fmax=0.01, steps=200)
    ref_d = ref.get_distance(0, 1)

    atoms = dimer()
    atoms.calc = ActiveGPCalculator(inner_calc=CountingEMT(),
                                   certify_below_force=CERTIFY)
    try:
        BFGS(atoms, logfile=None).run(fmax=0.01, steps=200)
        # The driver's own convergence claim, re-checked here because a
        # surrogate that reports a converged force it cannot back is the
        # failure this whole design guards against.
        assert np.max(np.abs(atoms.get_forces())) <= 0.02
        assert atoms.get_distance(0, 1) == pytest.approx(ref_d, abs=5e-3)
    finally:
        atoms.calc.close()


def test_costs_no_more_true_evaluations_than_the_bare_calculator():
    ref = dimer()
    ref_inner = CountingEMT()
    ref.calc = ref_inner
    BFGS(ref, logfile=None).run(fmax=0.01, steps=200)
    baseline = ref_inner.calls
    assert baseline > 0

    atoms = dimer()
    atoms.calc = ActiveGPCalculator(inner_calc=CountingEMT(),
                                   certify_below_force=CERTIFY)
    try:
        BFGS(atoms, logfile=None).run(fmax=0.01, steps=200)
        # No more than the bare calculator. A two-atom dimer is too
        # small for the surrogate to win on, so this is a no-regression
        # bound rather than a claim of saving; the saving is what the
        # Baker and Hermes campaigns measure.
        assert atoms.calc.oracle_calls <= baseline, (
            f"surrogate spent {atoms.calc.oracle_calls} true evaluations "
            f"against a bare-calculator baseline of {baseline}")
    finally:
        atoms.calc.close()


def test_epoch_is_stable_between_incorporations():
    atoms = dimer()
    atoms.calc = ActiveGPCalculator(inner_calc=CountingEMT(),
                                   certify_below_force=CERTIFY)
    try:
        atoms.get_potential_energy()
        first = atoms.calc.model_state
        atoms.get_potential_energy()
        assert atoms.calc.model_state == first, "epoch moved on a repeated query"
    finally:
        atoms.calc.close()
