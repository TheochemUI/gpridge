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


def test_two_signed_negative_modes_are_higher_order_when_one_mode_is_unsigned():
    """A mode inside the stencil floor must not hide a second negative mode.

    The fixed 0.01 A stencil on this noisy quadratic leaves the softest
    bond unsigned and still signs two negative curvatures. That index is
    higher-order: the dimer leaves along the extra negative mode.
    """
    atoms = Atoms("H3", positions=[[0, 0, 0], [1, 0, 0], [0.2, 0.9, 0]])
    hessian = _three_bond_hessian(atoms, [-0.2, -0.05, 1e-4])
    generator = np.random.default_rng(7).normal(size=(9, 9))
    atoms.calc = NoisyQuadraticCalculator(
        atoms.positions, hessian, 0.002 * (generator - generator.T)
    )

    report = analyze_saddle(atoms)

    assert report["n_imaginary"] == 2
    assert report["n_unresolved_vibrational_modes"] == 1
    assert report["index"] == "higher_order"
    assert report["certified"] is False
