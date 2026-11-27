"""Stored oracle measurements preserve independent Cartesian saddle analysis."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from oracle_stencil import OracleStencilCalculator
from validate_saddle import EV_PER_ANG2_AMU_TO_INV_CM, analyze_saddle


class QuadraticCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, center, hessian):
        super().__init__()
        self.center = center.copy().ravel()
        self.hessian = hessian
        self.oracle_calls = 0

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        delta = self.atoms.positions.ravel() - self.center
        self.results = {
            "energy": float(0.5 * delta @ self.hessian @ delta),
            "forces": -(self.hessian @ delta).reshape(-1, 3),
        }
        self.oracle_calls += 1


def measured_stencil(atoms):
    center = atoms.positions.ravel()
    dimension = center.size
    direction = np.arange(1.0, dimension + 1.0)
    direction /= np.linalg.norm(direction)
    hessian = np.eye(dimension) - 8 * np.outer(direction, direction)
    points = [center.copy()]
    for axis in np.eye(dimension):
        points.extend((center + 0.01 * axis, center - 0.01 * axis))
    delta = np.asarray(points) - center
    return hessian, {
        "schema_version": 1,
        "complete": True,
        "displacement_A": 0.01,
        "wall_s": 0.5,
        "oracle_calls": 2 * dimension + 1,
        "atomic_numbers": atoms.numbers.tolist(),
        "cell_A": atoms.cell.array.ravel().tolist(),
        "positions_A": np.asarray(points).tolist(),
        "energies_eV": (0.5 * np.einsum("ij,jk,ik->i", delta, hessian, delta)).tolist(),
        "gradients_eV_per_A": (delta @ hessian).tolist(),
    }


@pytest.mark.parametrize(
    "atoms",
    [
        Atoms("HF", positions=[[0, 0, 0], [1, 0, 0]], cell=[12, 12, 12]),
        Atoms("H2O", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], cell=[12, 12, 12]),
    ],
)
def test_stored_measurements_preserve_linear_and_nonlinear_spectra(tmp_path, atoms):
    hessian, stencil = measured_stencil(atoms)
    path = tmp_path / "stencil.json"
    path.write_text(json.dumps(stencil))
    live = QuadraticCalculator(atoms.positions, hessian)
    atoms.calc = live
    expected = analyze_saddle(atoms)
    stored = OracleStencilCalculator(path)
    stored.attach(atoms)
    actual = analyze_saddle(atoms)
    assert expected.keys() == actual.keys()
    for field in expected:
        got = actual[field]
        want = expected[field]
        if isinstance(want, str):
            assert got == want
            continue
        np.testing.assert_allclose(got, want, rtol=1e-10, atol=2e-5)
    assert live.oracle_calls == stencil["oracle_calls"]
    assert stored.recorded_oracle_calls == stencil["oracle_calls"]
    assert stored.oracle_calls == 0
    assert stored.measurements_used == stencil["oracle_calls"]


class SpringCalculator(Calculator):
    """Harmonic springs between atom pairs: invariant under rigid motion."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, springs):
        super().__init__()
        self.springs = springs
        self.oracle_calls = 0

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        positions = self.atoms.positions
        energy = 0.0
        forces = np.zeros_like(positions)
        for (i, j), (stiffness, rest) in self.springs.items():
            bond = positions[j] - positions[i]
            length = np.linalg.norm(bond)
            stretch = length - rest
            energy += 0.5 * stiffness * stretch * stretch
            pull = stiffness * stretch * bond / length
            forces[j] -= pull
            forces[i] += pull
        self.results = {"energy": float(energy), "forces": forces}
        self.oracle_calls += 1


def vibrational_directions(atoms):
    """Orthonormal Cartesian rows spanning ker(R^T M), as the driver measures."""
    positions = atoms.positions
    relative = positions - positions.mean(axis=0)
    rigid = np.zeros((positions.size, 6))
    for axis in range(3):
        rigid[axis::3, axis] = 1.0
        rigid[:, 3 + axis] = np.cross(np.eye(3)[axis], relative).ravel()
    weighted = rigid * np.repeat(atoms.get_masses(), 3)[:, None]
    left, values, _ = np.linalg.svd(weighted, full_matrices=True)
    return left[:, int(np.count_nonzero(values > 1e-10)) :].T


def test_directional_stencil_reaches_the_cartesian_index(tmp_path):
    atoms = Atoms(
        "HCNO",
        positions=[[0, 0, 0], [1.1, 0, 0], [0.3, 1.2, 0], [0.4, 0.5, 1.3]],
    )
    distances = atoms.get_all_distances()
    springs = {
        (i, j): (-1.5 if (i, j) == (0, 1) else 2.0 + i + j, distances[i, j])
        for i in range(4)
        for j in range(i + 1, 4)
    }
    live = SpringCalculator(springs)
    atoms.calc = live
    expected = analyze_saddle(atoms)
    assert live.oracle_calls == 2 * 12 + 1

    directions = vibrational_directions(atoms)
    assert directions.shape == (6, 12)
    center = atoms.positions.ravel().copy()
    points = [center]
    for direction in directions:
        points.extend((center + 0.01 * direction, center - 0.01 * direction))
    energies, gradients = [], []
    probe = atoms.copy()
    probe.calc = SpringCalculator(springs)
    for point in points:
        probe.set_positions(point.reshape(-1, 3))
        energies.append(probe.get_potential_energy())
        gradients.append(-probe.get_forces().ravel())
    stencil = {
        "schema_version": 3,
        "complete": True,
        "displacement_A": 0.01,
        "wall_s": 0.5,
        "oracle_calls": len(points),
        "atomic_numbers": atoms.numbers.tolist(),
        "cell_A": atoms.cell.array.ravel().tolist(),
        "positions_A": np.asarray(points).tolist(),
        "directions": directions.tolist(),
        "energies_eV": energies,
        "gradients_eV_per_A": np.asarray(gradients).tolist(),
    }
    path = tmp_path / "directional.json"
    path.write_text(json.dumps(stencil))
    stored = OracleStencilCalculator(path)
    assert stored.measurement_count == 2 * 6 + 1
    replay = atoms.copy()
    stored.attach(replay)
    actual = analyze_saddle(replay, directions=stored.directions)
    assert actual["index"] == expected["index"] == "first_order"
    assert actual["n_imaginary"] == expected["n_imaginary"] == 1
    assert (
        actual["n_unresolved_vibrational_modes"]
        == expected["n_unresolved_vibrational_modes"]
        == 0
    )
    np.testing.assert_allclose(
        actual["vibrational_frequencies_cm_inv"],
        expected["vibrational_frequencies_cm_inv"],
        rtol=1e-4,
    )
    assert stored.oracle_calls == 0
    assert stored.measurements_used == 2 * 6 + 1

    bent = dict(stencil)
    bent["directions"] = (2.0 * directions).tolist()
    bent_path = tmp_path / "bent.json"
    bent_path.write_text(json.dumps(bent))
    with pytest.raises(ValueError, match="orthonormal"):
        OracleStencilCalculator(bent_path)


@pytest.mark.parametrize("damage", ["incomplete", "coordinate", "nonfinite", "count"])
def test_invalid_or_incomplete_measurements_are_rejected(tmp_path, damage):
    _, stencil = measured_stencil(Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]]))
    if damage == "incomplete":
        stencil["complete"] = False
    elif damage == "coordinate":
        stencil["positions_A"][1][2] += 0.001
    elif damage == "nonfinite":
        stencil["gradients_eV_per_A"][2][0] = float("nan")
    else:
        stencil["oracle_calls"] -= 1
    path = tmp_path / "stencil.json"
    path.write_text(json.dumps(stencil))
    with pytest.raises(ValueError):
        OracleStencilCalculator(path)


@pytest.mark.parametrize("change", ["positions", "numbers", "cell"])
def test_queries_cannot_change_the_geometry_or_species(tmp_path, change):
    atoms = Atoms("HF", positions=[[0, 0, 0], [1, 0, 0]], cell=[12, 12, 12])
    _, stencil = measured_stencil(atoms)
    path = tmp_path / "stencil.json"
    path.write_text(json.dumps(stencil))
    stored = OracleStencilCalculator(path)
    stored.attach(atoms)
    if change == "positions":
        atoms.positions[0, 0] += 0.005
    elif change == "numbers":
        atoms.numbers[0] = 2
    else:
        atoms.cell[0, 0] += 0.1
    with pytest.raises(ValueError):
        atoms.get_forces()
    assert stored.oracle_calls == 0


def test_stencil_cannot_be_attached_to_a_different_saddle(tmp_path):
    atoms = Atoms("HF", positions=[[0, 0, 0], [1, 0, 0]])
    _, stencil = measured_stencil(atoms)
    path = tmp_path / "stencil.json"
    path.write_text(json.dumps(stencil))
    stored = OracleStencilCalculator(path)
    atoms.positions[1, 0] += 0.001
    with pytest.raises(ValueError):
        stored.attach(atoms)


def test_validation_cli_consumes_native_measurements_without_a_model(
    tmp_path, monkeypatch, capsys
):
    from validate_saddle import main

    atoms = Atoms("HF", positions=[[0, 0, 0], [1, 0, 0]], cell=[12, 12, 12])
    hessian, stencil = measured_stencil(atoms)
    path = tmp_path / "stencil.json"
    path.write_text(json.dumps(stencil))
    atoms.calc = QuadraticCalculator(atoms.positions, hessian)
    expected = analyze_saddle(atoms)
    monkeypatch.setattr(sys, "argv", ["validate_saddle", "--oracle-stencil", str(path)])
    assert main() == 0
    actual = json.loads(capsys.readouterr().out)
    assert actual["n_atoms"] == 2
    assert actual["n_imaginary"] == expected["n_imaginary"]
    np.testing.assert_allclose(
        actual["frequencies_cm_inv"],
        expected["frequencies_cm_inv"],
        rtol=1e-10,
        atol=2e-5,
    )
    assert actual["oracle_stencil"]["oracle_calls"] == 13
    assert actual["oracle_stencil"]["additional_oracle_calls"] == 0
    assert actual["oracle_stencil"]["measurements_used"] == 13


def test_saddle_certificate_retains_the_mass_weighted_imaginary_mode():
    atoms = Atoms("HF", positions=[[0, 0, 0], [1, 0, 0]])
    bond = np.array([1.0, 0.0, 0.0, -1.0, 0.0, 0.0])
    hessian = -np.outer(bond, bond)
    atoms.calc = QuadraticCalculator(atoms.positions, hessian)
    report = analyze_saddle(atoms)
    assert report["n_imaginary"] == 1
    mode = np.asarray(report["imaginary_modes_cartesian"])[0].ravel()
    masses = np.repeat(atoms.get_masses(), 3)
    eigenvalue = float(mode @ hessian @ mode / (mode @ (masses * mode)))
    assert eigenvalue < 0
    np.testing.assert_allclose(hessian @ mode, eigenvalue * masses * mode, atol=1.0e-10)
    np.testing.assert_allclose(np.linalg.norm(mode), 1.0, atol=1.0e-12)
    assert atoms.calc.oracle_calls == 13


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_soft_bond_mode_is_not_a_rigid_mode(sign):
    atoms = Atoms("HF", positions=[[0, 0, 0], [1, 0.3, 0.4]])
    direction = atoms.positions[1] - atoms.positions[0]
    direction /= np.linalg.norm(direction)
    bond = np.concatenate((-direction, direction))
    inverse_mass_sum = np.sum(1 / atoms.get_masses())
    curvature = sign * (14.0 / EV_PER_ANG2_AMU_TO_INV_CM) ** 2 / inverse_mass_sum
    atoms.calc = QuadraticCalculator(atoms.positions, curvature * np.outer(bond, bond))
    report = analyze_saddle(atoms)
    assert report["n_dof"] == 1
    assert report["n_zero_modes_filtered_out"] == 5
    assert report["n_imaginary"] == int(sign < 0)
    assert report["is_first_order_saddle"] == (sign < 0)
    np.testing.assert_allclose(
        np.max(np.abs(report["frequencies_cm_inv"])), 14.0, atol=1.0e-9
    )
    assert atoms.calc.oracle_calls == 13


@pytest.mark.parametrize("negative_modes", [1, 2])
def test_nonlinear_saddle_index_counts_soft_physical_modes(negative_modes):
    atoms = Atoms("H3", positions=[[0, 0, 0], [1, 0, 0], [0.2, 0.9, 0]])
    hessian = np.zeros((9, 9))
    for (left, right), stiffness in zip(
        [(0, 1), (1, 2), (0, 2)],
        [-0.0003, -0.0002 if negative_modes == 2 else 0.0002, 0.1],
    ):
        direction = atoms.positions[right] - atoms.positions[left]
        direction /= np.linalg.norm(direction)
        bond = np.zeros((3, 3))
        bond[left] = -direction
        bond[right] = direction
        hessian += stiffness * np.outer(bond.ravel(), bond.ravel())
    atoms.calc = QuadraticCalculator(atoms.positions, hessian)
    report = analyze_saddle(atoms)
    assert report["n_dof"] == 3
    assert report["n_zero_modes_filtered_out"] == 6
    assert report["n_imaginary"] == negative_modes
    assert report["is_first_order_saddle"] == (negative_modes == 1)
    assert all(
        -50.0 < frequency < 0.0 for frequency in report["imaginary_frequencies_cm_inv"]
    )
    assert atoms.calc.oracle_calls == 19


class NoisyQuadraticCalculator(QuadraticCalculator):
    """Quadratic forces with a fixed antisymmetric measurement error."""

    def __init__(self, center, hessian, antisymmetric):
        super().__init__(center, hessian)
        self.antisymmetric = antisymmetric

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        delta = self.atoms.positions.ravel() - self.center
        self.results["forces"] = -((self.hessian + self.antisymmetric) @ delta).reshape(
            -1, 3
        )


def _three_bond_hessian(atoms, stiffnesses):
    hessian = np.zeros((9, 9))
    for (left, right), stiffness in zip([(0, 1), (1, 2), (0, 2)], stiffnesses):
        direction = atoms.positions[right] - atoms.positions[left]
        direction /= np.linalg.norm(direction)
        bond = np.zeros((3, 3))
        bond[left] = -direction
        bond[right] = direction
        hessian += stiffness * np.outer(bond.ravel(), bond.ravel())
    return hessian


def test_stencil_resolution_leaves_modes_below_the_force_noise_unresolved():
    atoms = Atoms("H3", positions=[[0, 0, 0], [1, 0, 0], [0.2, 0.9, 0]])
    hessian = _three_bond_hessian(atoms, [-0.1, -0.0003, 0.1])
    generator = np.random.default_rng(7).normal(size=(9, 9))
    antisymmetric = 0.002 * (generator - generator.T)

    exact = analyze_saddle(
        Atoms(
            "H3",
            positions=atoms.positions.copy(),
            calculator=QuadraticCalculator(atoms.positions, hessian),
        )
    )
    assert exact["stencil_resolution_eV_per_A2_amu"] < 1.0e-12
    assert exact["n_imaginary"] == 2
    assert exact["n_unresolved_vibrational_modes"] == 0

    noisy_atoms = Atoms("H3", positions=atoms.positions.copy())
    noisy_atoms.calc = NoisyQuadraticCalculator(atoms.positions, hessian, antisymmetric)
    noisy = analyze_saddle(noisy_atoms)
    masses = np.repeat(noisy_atoms.get_masses(), 3)
    weighted = antisymmetric / np.sqrt(np.outer(masses, masses))
    np.testing.assert_allclose(
        noisy["stencil_resolution_eV_per_A2_amu"], np.linalg.norm(weighted, 2)
    )
    # The stiff bond is resolved far beyond the noise; the soft bond is not.
    soft = 0.0003 / np.sum(1 / noisy_atoms.get_masses()[[1, 2]])
    assert soft < noisy["stencil_resolution_eV_per_A2_amu"] < 0.1
    assert noisy["n_imaginary"] == 1
    assert not noisy["is_first_order_saddle"]
    assert noisy["n_unresolved_vibrational_modes"] == 1
    assert noisy_atoms.calc.oracle_calls == 19


@pytest.mark.parametrize(
    "atoms",
    [
        Atoms("HF", positions=[[0, 0, 0], [1, 0, 0]], cell=[30, 30, 30]),
        Atoms("H2O", positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], cell=[30, 30, 30]),
    ],
)
def test_reused_center_preserves_full_stencil_spectrum(tmp_path, atoms):
    _, stencil = measured_stencil(atoms)
    path = tmp_path / "stencil.json"
    path.write_text(json.dumps(stencil))
    fresh = OracleStencilCalculator(path)
    fresh.attach(atoms)
    expected = analyze_saddle(atoms)
    stencil["center_reused"] = True
    stencil["oracle_calls"] -= 1
    path.write_text(json.dumps(stencil))
    reused = OracleStencilCalculator(path)
    reused.attach(atoms)
    actual = analyze_saddle(atoms)
    assert actual.keys() == expected.keys()
    for field in expected:
        np.testing.assert_array_equal(actual[field], expected[field])
    assert reused.center_reused is True
    assert reused.recorded_oracle_calls == 6 * len(atoms)
    assert reused.measurement_count == 6 * len(atoms) + 1
    assert reused.measurements_used == reused.measurement_count
    assert reused.oracle_calls == 0
    np.testing.assert_array_equal(reused.positions, fresh.positions)
    np.testing.assert_array_equal(reused.energies, fresh.energies)
    np.testing.assert_array_equal(reused.gradients, fresh.gradients)


@pytest.mark.parametrize(
    ("marker", "calls"),
    [
        (True, 13),
        (True, 11),
        (False, 12),
        ("true", 12),
        (1, 12),
        (0, 13),
        (None, 13),
        (True, 12.0),
    ],
)
def test_reused_center_requires_boolean_marker_and_exact_call_count(
    tmp_path, marker, calls
):
    _, stencil = measured_stencil(Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]]))
    stencil["center_reused"] = marker
    stencil["oracle_calls"] = calls
    path = tmp_path / "stencil.json"
    path.write_text(json.dumps(stencil))
    with pytest.raises(ValueError, match="measurements or call count"):
        OracleStencilCalculator(path)


@pytest.mark.parametrize("damage", ["coordinate", "gradient_shape", "nonfinite"])
def test_reused_center_keeps_complete_finite_geometry_requirements(tmp_path, damage):
    _, stencil = measured_stencil(Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]]))
    stencil["center_reused"] = True
    stencil["oracle_calls"] -= 1
    if damage == "coordinate":
        stencil["positions_A"][1][2] += 0.001
    elif damage == "gradient_shape":
        stencil["gradients_eV_per_A"] = [
            row[:3] for row in stencil["gradients_eV_per_A"]
        ]
    else:
        stencil["gradients_eV_per_A"][0][0] = float("nan")
    path = tmp_path / "stencil.json"
    path.write_text(json.dumps(stencil))
    with pytest.raises(ValueError):
        OracleStencilCalculator(path)


def test_explicit_fresh_marker_requires_every_physical_call(tmp_path):
    _, stencil = measured_stencil(Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]]))
    stencil["center_reused"] = False
    path = tmp_path / "stencil.json"
    path.write_text(json.dumps(stencil))
    stored = OracleStencilCalculator(path)
    assert stored.center_reused is False
    assert stored.recorded_oracle_calls == stored.measurement_count == 13


def test_reused_center_retains_raw_absolute_energy_and_gradient_bits(tmp_path):
    atoms = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]])
    _, stencil = measured_stencil(atoms)
    stencil["center_reused"] = True
    stencil["oracle_calls"] -= 1
    stencil["energies_eV"][0] = -97482.92750094149
    stencil["gradients_eV_per_A"][0][0] = -0.0
    path = tmp_path / "stencil.json"
    path.write_text(json.dumps(stencil))
    stored = OracleStencilCalculator(path)
    stored.attach(atoms)
    assert atoms.get_potential_energy() == stencil["energies_eV"][0]
    np.testing.assert_array_equal(
        atoms.get_forces(), -stored.gradients[0].reshape(-1, 3)
    )
    assert np.signbit(stored.gradients[0, 0])
    assert not np.signbit(atoms.get_forces()[0, 0])
    assert stored.measurements_used == 1
    assert stored.oracle_calls == 0
