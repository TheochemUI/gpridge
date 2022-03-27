import pyegpr as egpr
import numpy as np
import pytest

TOL_TEST = 1e-03

def test_eam():
    positions = np.loadtxt("InputAtomsPositions.dat")
    f_ref = np.loadtxt("ReferenceFCuH2.dat")
    box_dims = np.diagflat([10.0, 10.0, 10.0])
    mid_point = np.array([0, 0, 0.40150089545845091, 0, 0, 3.29849910454155237]).reshape(2,3)
    natoms = positions.shape[0]

    eam_pot = egpr.EAMPotential()
    coord_dat = egpr.coord()
    coord_dat.assignFromEigenMatrix(positions)

    energy, forces = eam_pot.energy_and_forces(natoms, coord_dat, box_dims)

    assert energy == -696.58719149384660
    np.testing.assert_almost_equal(forces, f_ref, TOL_TEST)
