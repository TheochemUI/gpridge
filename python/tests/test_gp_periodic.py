"""A periodic GP represents lattice-equivalent geometries by the same prediction."""

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.lj import LennardJones

from gpr_optim.gp import GaussianProcess


def geometry(distance=1.3):
    return Atoms(
        "Ar2",
        positions=[[0.2, 0.4, 0.6], [8.2 - distance, 0.4, 0.6]],
        cell=np.eye(3) * 8.0,
        pbc=True,
    )


def test_periodic_prediction_is_invariant_under_a_lattice_translation():
    model = GaussianProcess()
    for distance in (1.2, 1.3, 1.4):
        atoms = geometry(distance)
        atoms.calc = LennardJones()
        model.observe(atoms)
    model.fit()
    atoms = geometry(1.27)
    shifted = atoms.copy()
    shifted.positions[1] += atoms.cell[0]

    energy, forces = model.predict(atoms)
    shifted_energy, shifted_forces = model.predict(shifted)

    assert np.isfinite(energy)
    assert np.isfinite(forces).all()
    assert shifted_energy == pytest.approx(energy, rel=1e-10, abs=1e-10)
    np.testing.assert_allclose(shifted_forces, forces, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("change", ["cell", "periodicity", "species"])
def test_incompatible_observation_is_rejected_before_an_oracle_call(change):
    atoms = geometry()
    model = GaussianProcess(template_atoms=atoms)
    if change == "cell":
        atoms.cell[0, 0] += 0.1
    elif change == "periodicity":
        atoms.pbc = False
    else:
        atoms.numbers[0] = 2
    # The geometry error must precede ASE's missing-calculator error.
    with pytest.raises(ValueError, match="cell|periodicity|atomic numbers"):
        model.observe(atoms)
    assert model.n_observations == 0


def test_changed_periodic_cell_cannot_enter_a_query():
    atoms = geometry()
    model = GaussianProcess(template_atoms=atoms)
    model._is_fit = True
    atoms.cell[1, 1] += 0.1
    with pytest.raises(ValueError, match="fixed periodic cell"):
        model.predict(atoms)


def test_partial_periodicity_is_explicitly_unsupported():
    atoms = geometry()
    atoms.pbc = [True, True, False]
    model = GaussianProcess()
    with pytest.raises(NotImplementedError, match="three periodic axes"):
        model.observe(atoms, energy=0.0, forces=np.zeros((2, 3)))
    assert model.n_observations == 0
