"""Exercise trajectory export through the native CON reader and writer."""

from types import SimpleNamespace

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.constraints import FixAtoms, FixCartesian
import readcon

from gpr_optim.neb import GPNEB


class CountingCalculator(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self):
        super().__init__()
        self.calls = 0

    def calculate(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("CON export must not call the potential")


def test_neb_con_preserves_constraints_identity_and_cell(tmp_path):
    images = []
    calculators = []
    for i in range(3):
        atoms = Atoms(
            "HOC",
            positions=[[0.1 + i / 10, 0.2, 0.3], [1, 2, 3], [2, 1, 0]],
            cell=[[5 + i, 1, 0], [0, 6, 1], [1, 0, 7]],
            pbc=[True, False, True],
            masses=[2.014, 15.999, 13.003],
            constraint=[FixCartesian(0, mask=[True, False, True]), FixAtoms([2])],
        )
        atoms.set_array("atom_id", np.array([41, 7, 93], dtype=np.int64))
        atoms.info["energy"] = float(i)
        atoms.calc = CountingCalculator()
        calculators.append(atoms.calc)
        images.append(atoms)
    neb = GPNEB.__new__(GPNEB)
    neb.images = images
    neb.gp = SimpleNamespace(chain=SimpleNamespace(label="map"))
    neb.barrier_eV = 2.0
    neb.max_energy_image = 1

    path = tmp_path / "band.con"
    neb.write_con(path)
    frames = readcon.read_con(str(path))

    assert len(frames) == 3
    assert [calc.calls for calc in calculators] == [0, 0, 0]
    assert [frame.energy for frame in frames] == [0.0, 1.0, 2.0]
    assert [frame.neb_bead for frame in frames] == [0, 1, 2]
    assert [frame.metadata["role"] for frame in frames] == [
        "reactant",
        "saddle",
        "product",
    ]
    for frame, original in zip(frames, images):
        by_id = {atom.atom_id: atom for atom in frame.atoms}
        assert set(by_id) == {41, 7, 93}
        assert list(by_id[41].fixed) == [True, False, True]
        assert list(by_id[7].fixed) == [False, False, False]
        assert list(by_id[93].fixed) == [True, True, True]
        assert frame.metadata["pbc"] == [True, False, True]
        np.testing.assert_allclose(frame.metadata["lattice_vectors"], original.cell)
        for i, atom_id in enumerate([41, 7, 93]):
            atom = by_id[atom_id]
            np.testing.assert_allclose([atom.x, atom.y, atom.z], original.positions[i])
            assert atom.mass == original.get_masses()[i]
