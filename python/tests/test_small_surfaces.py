# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Theochem @ Háskóli Íslands
# See LICENSE for details.

"""Small public surfaces: Surrogate labels, Baker board pins, rgpot-backed
calculator, and the message for a missing compiled extension."""

from __future__ import annotations

import numpy as np
import pytest

import gpr_optim
from gpr_optim.surrogate import Surrogate


def test_delta_sets_the_conditioning_gate_and_the_magnitude_cap():
    surrogate = Surrogate.laplace_slice().delta(uh_min_diag=1e-4, max_ratio=10.0)
    assert surrogate.delta_uh_min_diag == 1e-4
    assert surrogate.delta_max_ratio == 10.0
    assert surrogate.use_delta_method is True
    assert Surrogate.laplace_slice().delta().label == "lapslice+psis+delta"


def test_label_of_a_backend_other_than_map_or_laplace_slice():
    from dataclasses import replace

    bma = replace(Surrogate.map(), uncertainty_mode="bma")
    assert bma.label == "bma"
    assert bma.hssvd(no_output_norm=False).label == "bma+hssvd"
    assert bma.hssvd().label == "bma+hssvd+nonorm"
    assert repr(bma) == "Surrogate('bma')"


def test_baker_board_rejects_an_unknown_override():
    pytest.importorskip("gpr_optim._core")
    from gpr_optim.baker_board import production_baker_gpneb_config

    with pytest.raises(AttributeError, match="no field 'not_a_field'"):
        production_baker_gpneb_config(not_a_field=1)


def test_missing_extension_is_reported_against_the_name_that_needed_it(monkeypatch):
    monkeypatch.setattr(gpr_optim, "_core_import_error", ImportError("no _core"))
    with pytest.raises(AttributeError, match="needs the compiled _core extension"):
        gpr_optim.__getattr__(gpr_optim.__all__[0])
    with pytest.raises(AttributeError, match="no attribute 'unrelated'"):
        gpr_optim.__getattr__("unrelated")


def test_calculator_evaluates_an_rgpot_style_potential():
    pytest.importorskip("gpr_optim._core")
    ase = pytest.importorskip("ase")
    from ase import Atoms

    def rgpot_style(positions, atomic_numbers, cell):
        positions = np.asarray(positions)
        return 1.25, -0.5 * positions

    calc = gpr_optim.GPRCalculator.from_rgpot(rgpot_style)
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.8, 0, 0]], cell=[10, 10, 10])
    calc._evaluate_inner(atoms)
    assert calc.results["energy"] == 1.25
    np.testing.assert_allclose(calc.results["forces"], -0.5 * atoms.get_positions())
    assert calc.total_inner_calls == 1
    assert ase is not None
