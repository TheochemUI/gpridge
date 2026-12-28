"""Independent index refinement retains all physical directions and errors."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from validate_saddle import analyze_saddle, vibrational_basis


@pytest.mark.parametrize("weak", [-1e-4, 1e-4])
def test_adaptive_steps_reuse_the_half_stencil(weak):
    from validate_saddle import adaptive_positive_complement

    atoms = Atoms("H3", positions=np.zeros((3, 3)), masses=np.ones(3))
    modes = np.eye(9, 3)
    curvatures = np.array([-2.0, 0.0, 1.0])
    hessian = np.diag([-2.0, weak, 1.0])
    retained = []

    def measure(positions):
        for point in positions:
            assert not any(np.array_equal(point, old) for old in retained)
            retained.append(point.copy())
        gradients = positions @ modes @ hessian @ modes.T
        gradients[:, 1] += 100 * positions[:, 1] ** 3
        return gradients

    report = adaptive_positive_complement(atoms, curvatures, modes, 0.02, 0.01, measure)
    assert len(retained) == report["measurements"] == 10
    assert (report["positive_lower_bound"] > 0) == (weak > 0)
    assert (report["negative_pair_upper_bound"] < 0) == (weak < 0)
    assert len(report["refinement_rounds"]) == 4


def test_adaptive_step_resolves_off_diagonal_weak_block_error():
    from validate_saddle import (
        adaptive_positive_complement,
        refined_positive_complement,
    )

    atoms = Atoms("H3", positions=np.zeros((3, 3)), masses=np.ones(3))
    modes = np.eye(9, 6)
    curvatures = np.array([-2.0, 0.0, 0.0, 1.0, 2.0, 3.0])
    hessian = np.diag([-2.0, 1e-4, 0.01, 1.0, 2.0, 3.0])
    retained = []

    def measure(positions):
        for point in positions:
            assert not any(np.array_equal(point, old) for old in retained)
            retained.append(point.copy())
        gradients = positions @ modes @ hessian @ modes.T
        gradients[:, 1] += 160 * positions[:, 2] ** 3
        gradients[:, 2] += 480 * positions[:, 2] ** 2 * positions[:, 1]
        return gradients

    coarse = refined_positive_complement(atoms, curvatures, modes, 0.02, 0.01, measure)
    assert len(retained) == 8
    assert coarse["weak_lower_bound"] > 0
    assert coarse["weak_block_lower_bound"] <= 0
    assert coarse["positive_lower_bound"] <= 0
    retained.clear()
    report = adaptive_positive_complement(atoms, curvatures, modes, 0.02, 0.01, measure)
    assert len(retained) == report["measurements"] == 12
    assert report["refined_positive_modes"] == 2
    assert report["positive_lower_bound"] > 0
    assert report["negative_pair_upper_bound"] > 0
    assert report["weak_block_error"] < coarse["weak_block_error"]
    assert [row["step"] for row in report["refinement_rounds"]] == [0.01, 0.005]


def test_adaptive_complement_measures_only_the_new_mode():
    from validate_saddle import adaptive_positive_complement

    atoms = Atoms("H3", positions=np.zeros((3, 3)), masses=np.ones(3))
    modes = np.eye(9, 3)
    curvatures = np.array([-2.0, 0.0, 0.021])
    hessian = np.array([[-2.0, 0, 0], [0, 0.0005, 0.002], [0, 0.002, 0.021]])
    retained = []

    def measure(positions):
        for point in positions:
            assert not any(np.array_equal(point, old) for old in retained)
            retained.append(point.copy())
        return positions @ modes @ hessian @ modes.T

    report = adaptive_positive_complement(atoms, curvatures, modes, 0.02, 0.01, measure)
    assert len(retained) == report["measurements"] == 8
    assert report["refined_positive_modes"] == 2
    assert report["positive_lower_bound"] > 0.0003
    assert report["negative_pair_upper_bound"] > 0


@pytest.mark.parametrize("step, center, calls", [(0.01, 0.0, 6), (1e-30, 1.0, 1)])
def test_adaptive_roundoff_stays_unresolved(step, center, calls):
    from validate_saddle import adaptive_positive_complement

    atoms = Atoms("H3", positions=np.full((3, 3), center), masses=np.ones(3))
    modes = np.eye(9, 3)
    curvatures = np.array([-2.0, 0.0, 1.0])
    retained = []

    def measure(positions):
        for point in positions:
            assert not any(np.array_equal(point, old) for old in retained)
            retained.append(point.copy())
        return (positions - center) @ modes @ np.diag(curvatures) @ modes.T

    report = adaptive_positive_complement(atoms, curvatures, modes, 0.02, step, measure)
    assert len(retained) == report["measurements"] == calls
    assert report["positive_lower_bound"] <= 0
    assert report["negative_pair_upper_bound"] >= 0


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


@pytest.mark.parametrize("stage", ["stencil", "mode", "descent"])
def test_oracle_failure_restores_the_callers_geometry(monkeypatch, stage):
    from ase.optimize import LBFGS
    from validate_saddle import _live_refinement_evaluator, central_difference_stencil

    atoms = Atoms("HCO", positions=[[0, 0, 0], [1, 0, 0], [0.2, 0.9, 0]])
    atoms.calc = QuarticModeCalculator(atoms, 0.5)
    atoms.calc.cross = 0.0
    origin = atoms.positions.copy()
    error = RuntimeError("oracle rejected the displaced geometry")

    def reject(*args, **kwargs):
        assert not np.array_equal(atoms.positions, origin)
        raise error

    with pytest.raises(RuntimeError) as caught:
        if stage == "descent":
            monkeypatch.setattr(LBFGS, "run", reject)
            analyze_saddle(atoms, irc_step=0.1)
        else:
            monkeypatch.setattr(atoms, "get_forces", reject)
            if stage == "stencil":
                central_difference_stencil(atoms, 0.01)
            else:
                evaluate = _live_refinement_evaluator(atoms)
                evaluate([(origin + 0.01).ravel()])
    assert caught.value is error
    np.testing.assert_array_equal(atoms.positions, origin)


def test_launch_measurement_includes_the_refined_spectrum_without_replaying():
    from validate_saddle import EV_PER_ANG2_AMU_TO_INV_CM, measure_saddle

    atoms = Atoms("HCO", positions=[[0, 0, 0], [1, 0, 0], [0.2, 0.9, 0]])
    atoms.calc = QuarticModeCalculator(atoms, 0.01)
    probes = []

    def measure(points):
        probes.extend(points)
        return np.array([atoms.calc.energy_gradient(p)[1] for p in points])

    measured = measure_saddle(atoms, refinement_evaluator=measure)
    report = measured.report
    assert report["is_first_order_saddle"]
    assert len(probes) == report["index_refinement"]["measurements"] > 0
    np.testing.assert_array_equal(measured.forces, np.zeros((3, 3)))
    np.testing.assert_array_equal(
        measured.curvatures, report["index_refinement"]["refined_curvatures"]
    )
    modes = measured.mass_weighted_modes
    np.testing.assert_allclose(modes @ modes.T, np.eye(3), rtol=0, atol=1e-14)
    direction = np.asarray(report["imaginary_modes_cartesian"][0])
    q = direction.ravel() * np.sqrt(np.repeat(atoms.get_masses(), 3))
    assert abs(modes[0] @ (q / np.linalg.norm(q))) == pytest.approx(1.0, abs=1e-14)
    assert report["imaginary_frequencies_cm_inv"][0] == (
        -np.sqrt(-measured.curvatures[0]) * EV_PER_ANG2_AMU_TO_INV_CM
    )
    assert atoms.calc.oracle_calls == 1 + 6 * len(atoms)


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
    json.dumps(report, allow_nan=False)
    if lowest > 0:
        assert 0 < report["index_refinement"]["minimum_lower_bound"] <= lowest
        assert report["n_unresolved_vibrational_modes"] == 0
    elif lowest == 0:
        assert report["index_refinement"]["minimum_lower_bound"] <= 0
        assert report["n_unresolved_vibrational_modes"] > 0
    np.testing.assert_array_equal(atoms.positions.ravel(), calculator.center)


@pytest.mark.parametrize("cross", [0.0, 0.15])
def test_minimum_requires_bound_on_the_coupling_of_the_lowest_mode(cross):
    from validate_saddle import adaptive_positive_complement

    atoms = Atoms("H3", positions=np.zeros((3, 3)), masses=np.ones(3))
    modes = np.eye(9, 3)
    hessian = np.array([[0.01, cross, 0.0], [cross, 1.0, 0.0], [0.0, 0.0, 2.0]])
    report = adaptive_positive_complement(
        atoms,
        np.array([0.0, 1.0, 2.0]),
        modes,
        0.02,
        0.01,
        lambda positions: positions @ modes @ hessian @ modes.T,
    )
    json.dumps(report, allow_nan=False)
    assert report["measurements"] == 4
    assert report["positive_lower_bound"] > 0
    assert report["minimum_lower_bound"] <= np.linalg.eigvalsh(hessian)[0]
    assert (report["minimum_lower_bound"] > 0) == (cross == 0)


@pytest.mark.parametrize("curvature", [-0.01, 0.0, 0.01])
def test_single_mode_refinement_has_no_complement_or_pair(curvature):
    from validate_saddle import adaptive_positive_complement

    atoms = Atoms("H2", positions=np.zeros((2, 3)), masses=np.ones(2))
    report = adaptive_positive_complement(
        atoms,
        np.array([0.0]),
        np.eye(6, 1),
        0.02,
        0.01,
        lambda positions: curvature * positions,
    )
    json.dumps(report, allow_nan=False)
    assert report["positive_lower_bound"] is None
    assert report["negative_pair_upper_bound"] is None
    assert (report["minimum_lower_bound"] > 0) == (curvature > 0)
    assert (report["negative_upper_bound"] < 0) == (curvature < 0)


@pytest.mark.parametrize("coupling", [0.0, 0.1])
def test_signed_weak_block_retains_the_complete_tail_without_extra_calls(coupling):
    from validate_saddle import refined_positive_complement

    atoms = Atoms("H4", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    modes = vibrational_basis(atoms)
    curvatures = np.array([-2.0, 0.0, 0.0, 0.0, 1.0, 2.0])
    hessian = np.diag(curvatures)
    hessian[1:4, 1:4] = 0.009
    hessian[np.arange(1, 4), np.arange(1, 4)] = 0.01
    hessian[1, 4] = hessian[4, 1] = coupling
    chart = np.sqrt(np.repeat(atoms.get_masses(), 3))[:, None] * modes
    retained = []

    def measure(positions):
        retained.extend(positions)
        displacement = positions - atoms.positions.ravel()
        return displacement @ chart @ hessian @ chart.T

    report = refined_positive_complement(atoms, curvatures, modes, 0.02, 0.01, measure)
    assert len(retained) == report["measurements"] == 12
    assert report["negative_upper_bound"] < 0
    assert np.linalg.eigvalsh(report["comparison_matrix"])[0] < 0
    assert (report["positive_lower_bound"] > 0) == (coupling == 0)
    assert report["positive_lower_bound"] <= np.linalg.eigvalsh(hessian[1:, 1:])[0]


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_rotated_envelope_bounds_every_error_and_tail_vertex(scale):
    from itertools import product

    from validate_saddle import rotated_positive_comparison

    block = np.eye(3) * 0.1 + np.full((3, 3), 0.9)
    errors = np.array(
        [[0.002, 0.003, 0.005], [0.003, 0.02, 0.004], [0.005, 0.004, 0.001]]
    )
    coupling = np.array([[0.005, 0.01, 0.02]])
    report = rotated_positive_comparison(
        scale * block, scale * errors, scale * coupling, np.array([0.5 * scale]), 0.0
    )
    bound = report["positive_lower_bound"]
    assert bound > 0
    upper = np.triu_indices(3)
    for signs in product([-1, 1], repeat=9):
        actual = np.zeros((4, 4))
        actual[:3, :3] = block
        actual[upper] += np.asarray(signs[:6]) * errors[upper]
        actual[(upper[1], upper[0])] = actual[upper]
        actual[3, :3] = actual[:3, 3] = np.asarray(signs[6:]) * coupling[0]
        actual[3, 3] = 0.5
        assert bound <= np.linalg.eigvalsh(scale * actual)[0]


@pytest.mark.parametrize("curvature", [-1e-4, 1e-4])
def test_lowest_mode_refines_its_own_error_before_assigning_the_index(curvature):
    from validate_saddle import adaptive_positive_complement

    atoms = Atoms("H3", positions=np.zeros((3, 3)), masses=np.ones(3))
    modes = np.eye(9, 3)
    hessian = np.diag([curvature, 1.0, 2.0])
    seen = set()

    def measure(positions):
        for point in positions:
            key = tuple(point)
            assert key not in seen
            seen.add(key)
        gradients = positions @ modes @ hessian @ modes.T
        gradients[:, 0] += 100 * positions[:, 0] ** 3
        return gradients

    report = adaptive_positive_complement(
        atoms, np.array([0.0, 1.0, 2.0]), modes, 0.02, 0.01, measure
    )
    assert len(seen) == report["measurements"] == 10
    assert len(report["refinement_rounds"]) == 4
    assert (report["minimum_lower_bound"] > 0) == (curvature > 0)
    assert (report["negative_upper_bound"] < 0) == (curvature < 0)
    assert report["minimum_lower_bound"] <= curvature <= report["negative_upper_bound"]


@pytest.mark.parametrize("coupling", [0.1, 0.35])
def test_minimum_distinguishes_coupling_to_stiff_and_soft_modes(coupling):
    from validate_saddle import adaptive_positive_complement

    atoms = Atoms("H3", positions=np.zeros((3, 3)), masses=np.ones(3))
    modes = np.eye(9, 3)
    hessian = np.array([[0.01, 0.0, coupling], [0.0, 0.02, 0.0], [coupling, 0.0, 10.0]])
    report = adaptive_positive_complement(
        atoms,
        np.array([0.0, 0.02, 10.0]),
        modes,
        0.03,
        0.01,
        lambda positions: positions @ modes @ hessian @ modes.T,
    )
    assert report["measurements"] == 8
    bound = report["minimum_lower_bound"]
    assert bound <= np.linalg.eigvalsh(hessian)[0]
    assert (bound > 0) == (coupling == 0.1)


def test_retained_cartesian_columns_preserve_asymmetry_and_refinement():
    from validate_saddle import measure_saddle

    atoms = Atoms("HCO", positions=[[0, 0, 0], [1, 0, 0], [0.2, 0.9, 0]])
    atoms.calc = QuarticModeCalculator(atoms, 0.01)
    center = atoms.positions.ravel()
    step = 0.01

    def measure(points):
        return np.array([atoms.calc.energy_gradient(p)[1] for p in points])

    delta = np.eye(center.size) * step
    columns = ((measure(center + delta) - measure(center - delta)) / (2 * step)).T
    assert not np.array_equal(columns, columns.T)
    reference = measure_saddle(atoms, refinement_evaluator=measure)
    assert reference.report["index_refinement"]["measurements"] > 0
    assert atoms.calc.oracle_calls == 1 + 6 * len(atoms)
    atoms.calc.reset()
    replay = measure_saddle(
        atoms, cartesian_columns=columns, refinement_evaluator=measure
    )
    assert atoms.calc.oracle_calls == 2 + 6 * len(atoms)
    assert replay.report == reference.report
    np.testing.assert_array_equal(
        replay.mass_weighted_modes, reference.mass_weighted_modes
    )
    with pytest.raises(ValueError, match="cannot also specify directions"):
        measure_saddle(atoms, directions=np.eye(center.size), cartesian_columns=columns)
    for invalid in (columns[:, :-1], np.full_like(columns, np.nan)):
        with pytest.raises(ValueError, match="finite Cartesian"):
            measure_saddle(atoms, cartesian_columns=invalid)
