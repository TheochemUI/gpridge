"""The converged GP dimer publishes its mode, curvature, and absolute energy.

The search is the two-atom double well already used by
``test_dimer_atoms_configuration``. ``EXPECTED_ORACLE_CALLS`` is that
search's true-potential count on the unmodified library, so a result field
that spends another oracle call fails the comparison.
"""

import numpy as np
import pytest

ase = pytest.importorskip("ase")

# Measured on develop 9f783c7fb with this test's call (seed 42, fmax 0.05,
# steps 100, verbose False, one BLAS thread): the unmodified library
# reports 18 true-potential evaluations.
EXPECTED_ORACLE_CALLS = 18


class _DoubleWell:
    """Pair energy 4 (r - 1)^2 (r - 2)^2: minima at 1 and 2, barrier at 1.5."""

    @staticmethod
    def make():
        from ase.calculators.calculator import Calculator, all_changes

        class DoubleWell(Calculator):
            implemented_properties = ["energy", "forces"]

            def calculate(
                self, atoms=None, properties=("energy",), system_changes=all_changes
            ):
                super().calculate(atoms, properties, system_changes)
                d = atoms.positions[1] - atoms.positions[0]
                r = np.linalg.norm(d)
                u = (r - 1.0) * (r - 2.0)
                dv = 8.0 * u * (2.0 * r - 3.0)
                f1 = -dv * d / r
                self.results["energy"] = 4.0 * u * u
                forces = np.zeros((len(atoms), 3))
                forces[0], forces[1] = -f1, f1
                self.results["forces"] = forces

        return DoubleWell()


def _h2(separation):
    from ase import Atoms

    return Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [separation, 0.0, 0.0]],
        cell=[10.0, 10.0, 10.0],
        pbc=False,
    )


def _oracle_at(positions):
    atoms = _h2(1.5)
    atoms.set_positions(np.asarray(positions, dtype=np.float64).reshape(-1, 3))
    atoms.calc = _DoubleWell.make()
    energy = float(atoms.get_potential_energy())
    forces = np.asarray(atoms.get_forces(), dtype=np.float64).reshape(-1)
    return energy, forces


def _lowest_mode(positions, step=1.0e-4):
    """Lowest eigenpair of the energy Hessian from central force differences."""
    flat = np.asarray(positions, dtype=np.float64).reshape(-1)
    width = flat.size
    hessian = np.empty((width, width))
    for index in range(width):
        plus = flat.copy()
        minus = flat.copy()
        plus[index] += step
        minus[index] -= step
        _, force_plus = _oracle_at(plus)
        _, force_minus = _oracle_at(minus)
        hessian[:, index] = -(force_plus - force_minus) / (2.0 * step)
    hessian = 0.5 * (hessian + hessian.T)
    values, vectors = np.linalg.eigh(hessian)
    return float(values[0]), vectors[:, 0]


def test_converged_dimer_publishes_mode_curvature_and_absolute_energy():
    from gpridge import AtomicDimer, GaussianProcess
    from gpridge.dimer import GPDimer

    assert callable(AtomicDimer.get_final_orientation)

    start = _h2(1.35)
    start_energy, _ = _oracle_at(start.positions)
    dimer = GPDimer(
        start,
        oracle=_DoubleWell.make(),
        gp=GaussianProcess(uncertainty="map"),
        verbose=False,
        seed=42,
    )
    assert dimer.run(fmax=0.05, steps=100) is True
    assert dimer.termination_reason == "force_converged"
    assert dimer.oracle_calls == EXPECTED_ORACLE_CALLS

    mode = np.asarray(dimer.final_orientation, dtype=np.float64)
    assert mode.shape == dimer.atoms.positions.shape
    assert np.linalg.norm(mode) == pytest.approx(1.0, abs=1e-12)

    lowest, eigenvector = _lowest_mode(dimer.atoms.positions)
    cosine = abs(float(np.dot(mode.reshape(-1), eigenvector)))
    assert cosine > 0.99
    assert dimer.curvature < 0.0
    assert dimer.curvature == pytest.approx(lowest, rel=0.15, abs=0.5)

    saddle_energy, _ = _oracle_at(dimer.atoms.positions)
    assert dimer.absolute_energy_eV == pytest.approx(saddle_energy, abs=1e-10)
    assert dimer.energy_eV == pytest.approx(
        dimer.absolute_energy_eV - start_energy, abs=1e-10
    )
    assert dimer.energy_eV != pytest.approx(dimer.absolute_energy_eV, abs=1e-8)


def test_final_orientation_uses_the_position_layout_with_a_fixed_atom(monkeypatch):
    from ase import Atoms
    from ase.constraints import FixAtoms

    from gpridge.dimer import GPDimer
    from gpridge.gp import GaussianProcess

    captured = {}

    class _Dimer:
        def initialize(self, params, init_obs, middle, orient, cfg):
            captured["orient_width"] = np.asarray(orient).shape[-1]

        def get_gpr_model(self):
            return None

        def set_vibrational_stencil(self, mode):
            return None

        def execute(self, potential):
            return None

        def get_final_coord_of_mid_point(self):
            return np.zeros(6)

        def get_total_force_calls(self):
            return 1

        def get_iterations(self):
            return 1

        def get_final_energy(self):
            return 0.25

        def get_converged(self):
            return True

        def get_energy_zero_level(self):
            return 1.5

        def get_final_curvature(self):
            return -2.0

        def get_final_orientation(self):
            # Moving atoms are 1 then 2. Not unit, so the driver normalizes.
            return np.array([0.0, 2.0, 0.0, 0.0, 0.0, 0.0])

        def get_termination_reason(self):
            return "force_converged"

    monkeypatch.setattr("gpridge._core.AtomicDimer", _Dimer)
    monkeypatch.setattr("gpridge._core.PotentialWrapper", lambda fn: fn)

    atoms = Atoms(
        "H3",
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        cell=[8.0, 8.0, 8.0],
        pbc=False,
    )
    atoms.set_constraint(FixAtoms(indices=[0]))
    dimer = GPDimer(atoms, oracle=object(), gp=GaussianProcess(), verbose=False)
    assert dimer.run(fmax=0.05, steps=1) is True
    assert captured["orient_width"] == 6
    mode = dimer.final_orientation
    assert mode.shape == dimer.atoms.positions.shape
    np.testing.assert_allclose(mode[0], 0.0)
    np.testing.assert_allclose(mode[1], [0.0, 1.0, 0.0])
    np.testing.assert_allclose(mode[2], 0.0)
    assert dimer.curvature == pytest.approx(-2.0)
    assert dimer.absolute_energy_eV == pytest.approx(1.75)
    assert dimer.energy_eV == pytest.approx(0.25)


def test_start_at_the_saddle_publishes_the_certified_mode():
    """A start already under fmax still reports the certified eigenpair.

    The initial axis is perpendicular to the bond, so the unrotated axis
    cannot satisfy the cosine check. The stencil that certifies index 1
    is the only extra oracle work: one call at the start and two per
    Cartesian coordinate.
    """
    from gpridge import GaussianProcess
    from gpridge.dimer import GPDimer

    start = _h2(1.5)
    orient = np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64) / np.sqrt(
        2.0
    )
    dimer = GPDimer(
        start,
        oracle=_DoubleWell.make(),
        gp=GaussianProcess(uncertainty="map"),
        orient=orient,
        verbose=False,
        seed=42,
    )
    assert dimer.run(fmax=0.05, steps=100) is True
    assert dimer.termination_reason == "force_converged"
    assert dimer.oracle_calls == 13
    assert dimer.n_certificate_calls == 12

    np.testing.assert_array_equal(dimer.atoms.positions, start.positions)
    mode = np.asarray(dimer.final_orientation, dtype=np.float64)
    assert mode.shape == dimer.atoms.positions.shape
    assert np.linalg.norm(mode) == pytest.approx(1.0, abs=1e-12)
    assert abs(float(np.dot(mode.reshape(-1), orient.reshape(-1)))) < 0.1

    lowest, eigenvector = _lowest_mode(dimer.atoms.positions)
    cosine = abs(float(np.dot(mode.reshape(-1), eigenvector)))
    assert cosine > 0.99
    assert dimer.curvature < 0.0
    assert dimer.curvature == pytest.approx(lowest, rel=1e-3, abs=5e-3)

    saddle_energy, _ = _oracle_at(dimer.atoms.positions)
    assert dimer.absolute_energy_eV == pytest.approx(saddle_energy, abs=1e-10)
    assert dimer.absolute_energy_eV == pytest.approx(0.25, abs=1e-10)
    assert dimer.energy_eV == pytest.approx(0.0, abs=1e-10)
