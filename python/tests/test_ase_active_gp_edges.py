# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""ActiveGPCalculator construction and its oracle, without the engine library."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("ase")

from ase.calculators.emt import EMT

from gpr_optim import ase_active_gp


class _Engine:
    def __init__(self, oracle, **kwargs):
        self.oracle = oracle
        self.kwargs = kwargs


@pytest.fixture
def calculator(monkeypatch):
    monkeypatch.setattr(ase_active_gp, "ActiveGPEngine", _Engine)
    return ase_active_gp.ActiveGPCalculator(EMT(), certify_below_force=0.02)


def test_oracle_evaluates_a_free_cluster(calculator):
    energy, forces = calculator._oracle(
        np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]]), [29, 29], np.zeros((3, 3))
    )
    assert np.isfinite(energy)
    assert forces.shape == (2, 3)
    assert calculator._engine.kwargs["certify_below_force"] == 0.02


class _Recording(EMT):
    seen = None

    def calculate(self, atoms=None, *args, **kwargs):
        type(self).seen = atoms.copy()
        return super().calculate(atoms, *args, **kwargs)


def test_oracle_gives_a_boxed_geometry_a_periodic_cell(monkeypatch):
    monkeypatch.setattr(ase_active_gp, "ActiveGPEngine", _Engine)
    calculator = ase_active_gp.ActiveGPCalculator(_Recording())
    positions = np.array([[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]])
    calculator._oracle(positions, [29, 29], np.eye(3) * 12.0)
    assert _Recording.seen.pbc.all()
    np.testing.assert_allclose(_Recording.seen.cell.array, np.eye(3) * 12.0)
    calculator._oracle(positions, [29, 29], None)
    assert not _Recording.seen.pbc.any()


def test_without_ase_the_calculator_keeps_its_own_state(monkeypatch):
    monkeypatch.setattr(ase_active_gp, "_CALC_BASE", object)
    monkeypatch.setattr(ase_active_gp, "ActiveGPEngine", _Engine)
    calculator = ase_active_gp.ActiveGPCalculator(EMT())
    assert calculator.results == {}
    assert calculator.atoms is None
    assert calculator.parameters == {}
