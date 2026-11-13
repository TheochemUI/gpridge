"""An unresolved physical mode prevents an index-one certificate."""

import numpy as np
import pytest
from ase import Atoms

from test_oracle_stencil import NoisyQuadraticCalculator, _three_bond_hessian
from validate_saddle import analyze_saddle


@pytest.mark.parametrize("soft_stiffness", [-0.0003, 0.0, 0.0003])
def test_resolved_negative_mode_does_not_resolve_the_saddle_index(soft_stiffness):
    atoms = Atoms("H3", positions=[[0, 0, 0], [1, 0, 0], [0.2, 0.9, 0]])
    hessian = _three_bond_hessian(atoms, [-0.1, soft_stiffness, 0.1])
    generator = np.random.default_rng(7).normal(size=(9, 9))
    atoms.calc = NoisyQuadraticCalculator(
        atoms.positions, hessian, 0.002 * (generator - generator.T)
    )

    report = analyze_saddle(atoms)

    assert report["n_imaginary"] == 1
    assert report["n_unresolved_vibrational_modes"] == 1
    assert report["index"] == "unresolved"
    assert report["certified"] is False
    assert not report["is_first_order_saddle"]
    assert report["max_force_eV_per_A"] == 0.0
    assert atoms.calc.oracle_calls == 19
