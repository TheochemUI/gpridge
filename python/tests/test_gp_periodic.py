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


def fitted(pbc, distances=(1.2, 1.3, 1.4)):
    model = GaussianProcess()
    for distance in distances:
        atoms = geometry(distance)
        atoms.pbc = pbc
        atoms.calc = LennardJones()
        model.observe(atoms)
    return model.fit()


def slab(distance=1.27):
    atoms = geometry(distance)
    atoms.pbc = [True, True, False]
    return atoms


def test_slab_prediction_is_invariant_along_periodic_axes_only():
    model = fitted([True, True, False])
    atoms = slab()
    energy, forces = model.predict(atoms)
    for axis in (0, 1):
        shifted = atoms.copy()
        shifted.positions[1] += atoms.cell[axis]
        shifted_energy, shifted_forces = model.predict(shifted)
        assert shifted_energy == pytest.approx(energy, rel=1e-10, abs=1e-10)
        np.testing.assert_allclose(shifted_forces, forces, rtol=1e-10, atol=1e-10)
    # Along the open axis the shifted atom is 8 A away, a different geometry,
    # while a fully periodic model maps the same shift onto the original.
    lifted = atoms.copy()
    lifted.positions[1] += atoms.cell[2]
    lifted_energy, _ = model.predict(lifted)
    assert abs(lifted_energy - energy) > 1e-3
    periodic = fitted(True)
    full, full_lifted = atoms.copy(), lifted.copy()
    full.pbc = full_lifted.pbc = True
    assert periodic.predict(full_lifted)[0] == pytest.approx(
        periodic.predict(full)[0], rel=1e-10, abs=1e-10
    )


def test_slab_agrees_with_the_core_on_the_full_cell_without_wrapping():
    # The core given the full 8 A cell takes images along z as well; with
    # both atoms in one z plane no image along z is nearer, so the slab and
    # the fully periodic model see the same distances.
    periodic = fitted(True)
    slab_model = fitted([True, True, False])
    atoms = slab()
    full = atoms.copy()
    full.pbc = True
    energy, forces = slab_model.predict(atoms)
    core_energy, core_forces = periodic.predict(full)
    assert energy == pytest.approx(core_energy, rel=1e-8, abs=1e-10)
    np.testing.assert_allclose(forces, core_forces, rtol=1e-8, atol=1e-10)


def test_slab_open_axis_takes_no_image():
    # 5 A apart along z in an 8 A cell: the fully periodic model wraps the
    # pair to 3 A, the slab keeps 5 A. The slab equals the isolated model,
    # whose training pairs are within one cell along x already.
    isolated = GaussianProcess()
    for distance in (1.2, 1.3, 1.4):
        atoms = geometry(distance)
        atoms.positions[1, 0] = 0.2 + distance
        atoms.pbc = False
        atoms.calc = LennardJones()
        isolated.observe(atoms)
    isolated.fit()
    slab_model = GaussianProcess()
    for distance in (1.2, 1.3, 1.4):
        atoms = geometry(distance)
        atoms.positions[1, 0] = 0.2 + distance
        atoms.pbc = [True, True, False]
        atoms.calc = LennardJones()
        slab_model.observe(atoms)
    slab_model.fit()
    query = geometry()
    query.positions[1] = query.positions[0] + [0.0, 0.0, 5.0]
    query.pbc = [True, True, False]
    open_query = query.copy()
    open_query.pbc = False
    assert slab_model.predict(query)[0] == pytest.approx(
        isolated.predict(open_query)[0], rel=1e-10, abs=1e-12
    )


def test_slab_open_axis_needs_no_cell_vector():
    atoms = slab()
    atoms.cell[2] = 0.0
    model = GaussianProcess(template_atoms=slab())
    model.observe(atoms, energy=0.0, forces=np.zeros((2, 3)))
    assert model.n_observations == 1


def test_dependent_periodic_cell_vectors_are_refused():
    atoms = slab()
    atoms.cell[1] = atoms.cell[0]
    model = GaussianProcess()
    with pytest.raises(ValueError, match="linearly independent"):
        model.observe(atoms, energy=0.0, forces=np.zeros((2, 3)))
    assert model.n_observations == 0
