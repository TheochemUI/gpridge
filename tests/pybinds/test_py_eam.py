import pyegpr as egpr
import numpy as np
import pytest

TOL_TEST = 1e-03

def test_eam(test_refdat):
    auxpath = test_refdat / "gpr" / "auxiliary"
    positions = np.loadtxt(auxpath / "InputRCuH2.dat")
    f_ref = np.loadtxt(auxpath / "ReferenceFCuH2.dat")
    box_dims = np.diagflat([15.3455999999999992, 21.7020000000000017, 100.0])
    natoms = positions.shape[0]

    eam_pot = egpr.EAMPotential()
    coord_dat = egpr.coord()
    coord_dat.assignFromEigenMatrix(positions)

    energy, forces = eam_pot.energy_and_forces(natoms, coord_dat, box_dims)

    assert energy == -696.58719149384660
    np.testing.assert_almost_equal(forces, f_ref, TOL_TEST)
