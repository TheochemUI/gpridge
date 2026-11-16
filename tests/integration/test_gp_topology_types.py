"""seams-core types preserve species, graph symmetry, and endpoint identity."""

import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms

pytest.importorskip("pydseams")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from gp_environment_types import environment_types


def partition(types):
    return types[:, None] == types[None, :]


def test_species_colours_distinguish_matching_uncoloured_graphs():
    atoms = Atoms("H2HO", positions=[[0, 0, 0], [0.74, 0, 0], [8, 0, 0], [8.97, 0, 0]])
    types, report = environment_types([atoms], descriptor="topology")
    assert types[0] == types[1]
    assert types[0] != types[2]
    assert len(set(types)) == 3
    assert report["reactive_atoms"] == []


def test_topology_types_preserve_periodic_images_and_permutations():
    atoms = Atoms(
        "H2HO",
        positions=[[0.1, 0.2, 0.3], [0.84, 0.2, 0.3], [6, 1, 1], [6.97, 1, 1]],
        cell=[[10, 0, 0], [3, 9, 0], [1, 2, 10]],
        pbc=True,
    )
    moved = atoms.copy()
    moved.positions[0] += 5 * atoms.cell[0] - 3 * atoms.cell[1]
    types, report = environment_types([atoms, moved], descriptor="topology")
    assert report["reactive_atoms"] == []
    order = [2, 3, 0, 1]
    reordered, _ = environment_types(
        [atoms[order], moved[order]], descriptor="topology"
    )
    np.testing.assert_array_equal(
        partition(types)[np.ix_(order, order)], partition(reordered)
    )


def test_topology_types_retain_reaction_roles():
    reactant = Atoms(
        "H6",
        positions=[
            [0, 0, 0],
            [0.74, 0, 0],
            [8, 0, 0],
            [8.74, 0, 0],
            [16, 0, 0],
            [16.74, 0, 0],
        ],
    )
    product = reactant.copy()
    product.positions[[0, 2]] = product.positions[[2, 0]]
    types, report = environment_types([reactant, product], descriptor="topology")
    assert report["reactive_atoms"] == [0, 1, 2, 3]
    assert len(set(types[:4])) == 1
    assert types[4] == types[5]
    assert types[0] != types[4]
