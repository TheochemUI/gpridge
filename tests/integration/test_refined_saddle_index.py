"""Independent index refinement retains all physical directions and errors."""

import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from validate_saddle import analyze_saddle, vibrational_basis


class QuarticModeCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, atoms, weak):
        super().__init__()
        self.center = atoms.positions.ravel().copy()
        self.chart = np.sqrt(np.repeat(atoms.get_masses(), 3))[
            :, None
        ] * vibrational_basis(atoms)
        self.curvatures = np.array([-2.0, weak, 1.0])
        self.cross = 500.0
        self.oracle_calls = 0

    def energy_gradient(self, position):
        q = self.chart.T @ (position - self.center)
        gradient = self.curvatures * q
        gradient[1] += self.cross * q[2] ** 3
        gradient[2] += 3 * self.cross * q[2] ** 2 * q[1]
        energy = 0.5 * q @ (self.curvatures * q) + self.cross * q[2] ** 3 * q[1]
        return energy, self.chart @ gradient

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        energy, gradient = self.energy_gradient(self.atoms.positions.ravel())
        self.results = {"energy": energy, "forces": -gradient.reshape(-1, 3)}
        self.oracle_calls += 1


@pytest.mark.parametrize("species", ["H3", "HCO"])
@pytest.mark.parametrize("weak", [-0.01, 0.0, 0.01])
def test_refinement_resolves_only_the_complete_positive_restriction(species, weak):
    atoms = Atoms(species, positions=[[0, 0, 0], [1, 0, 0], [0.2, 0.9, 0]])
    calculator = QuarticModeCalculator(atoms, weak)
    atoms.calc = calculator
    coarse = analyze_saddle(atoms)
    assert coarse["n_unresolved_vibrational_modes"] > 0
    assert not coarse["is_first_order_saddle"]
    retained = []

    def measure(positions):
        rows = [calculator.energy_gradient(point) for point in positions]
        retained.extend(
            (point.copy(), energy, gradient.copy())
            for point, (energy, gradient) in zip(positions, rows)
        )
        return np.array([gradient for _, gradient in rows])

    report = analyze_saddle(atoms, refinement_evaluator=measure)
    assert report["is_first_order_saddle"] == (weak > 0)
    assert report["index_refinement"]["measurements"] == len(retained)
    assert len(retained) >= 4
    assert report["index_refinement"]["physical_dimension"] == 3
    assert report["n_dof"] == 3
    assert report["max_force_eV_per_A"] == 0.0
    np.testing.assert_array_equal(atoms.positions.ravel(), calculator.center)
    if weak > 0:
        assert report["n_imaginary"] == 1
        assert report["n_unresolved_vibrational_modes"] == 0
        assert 0 < report["index_refinement"]["positive_lower_bound"] <= weak
    else:
        assert report["index_refinement"]["positive_lower_bound"] <= 0


def test_refinement_rejects_nonfinite_measured_gradients():
    atoms = Atoms("H3", positions=[[0, 0, 0], [1, 0, 0], [0.2, 0.9, 0]])
    atoms.calc = QuarticModeCalculator(atoms, 0.01)
    with pytest.raises(ValueError, match="refinement"):
        analyze_saddle(
            atoms, refinement_evaluator=lambda rows: np.full_like(rows, np.nan)
        )


@pytest.mark.parametrize("lowest", [-0.01, 0.0, 0.01])
def test_refinement_resolves_the_lowest_mode_without_accepting_a_minimum(lowest):
    atoms = Atoms("HCO", positions=[[0, 0, 0], [1, 0, 0], [0.2, 0.9, 0]])
    calculator = QuarticModeCalculator(atoms, 1.0)
    calculator.curvatures = np.array([lowest, 1.0, 2.0])
    atoms.calc = calculator
    coarse = analyze_saddle(atoms)
    assert coarse["n_imaginary"] == 0
    assert coarse["n_unresolved_vibrational_modes"] > 0
    retained = []

    def measure(positions):
        retained.extend(point.copy() for point in positions)
        return np.array([calculator.energy_gradient(point)[1] for point in positions])

    report = analyze_saddle(atoms, refinement_evaluator=measure)
    assert len(retained) == 4
    assert report["index_refinement"]["measurements"] == 4
    assert report["is_first_order_saddle"] == (lowest < 0)
    assert report["index_refinement"]["positive_lower_bound"] > 0
    if lowest < 0:
        assert report["index_refinement"]["negative_upper_bound"] < 0
        assert report["n_imaginary"] == 1
        assert report["n_unresolved_vibrational_modes"] == 0
    else:
        assert report["index_refinement"]["negative_upper_bound"] >= 0
        assert report["n_imaginary"] == 0
    np.testing.assert_array_equal(atoms.positions.ravel(), calculator.center)
