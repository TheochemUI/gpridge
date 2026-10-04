"""AtomicDimer.execute and GPDimer.run on an ASE structure."""

import numpy as np
import pytest

ase = pytest.importorskip("ase")


def _cu2():
    from ase import Atoms

    return Atoms(
        "Cu2",
        positions=[[0.0, 0.0, 0.0], [2.4, 0.0, 0.0]],
        cell=[12.0, 12.0, 12.0],
        pbc=False,
    )


def test_execute_rejects_an_uninitialized_atoms_configuration(harmonic_potential):
    from gpr_optim import AtomicDimer, Observation, PotentialWrapper
    from gpr_optim._adapters import atoms_config_from_ase
    from gpr_optim._api import default_parameters

    atoms = _cu2()
    n = 3 * len(atoms)
    params = default_parameters()
    empty = Observation()
    empty.R = np.zeros((0, n))
    empty.E = np.zeros((0, 1))
    empty.G = np.zeros((0, n))
    middle = Observation()
    middle.R = atoms.get_positions().reshape(1, -1)
    middle.E = np.zeros((0, 1))
    middle.G = np.zeros((0, n))
    orient = np.array([[1.0, 0.0, 0.0, -1.0, 0.0, 0.0]]) / np.sqrt(2.0)

    dimer = AtomicDimer()
    dimer.initialize(
        params, empty, middle, orient, atoms_config_from_ase(atoms)
    )
    with pytest.raises(ValueError, match="moving-atom set"):
        dimer.execute(PotentialWrapper(harmonic_potential))


def test_gp_dimer_runs_the_first_tutorial_example():
    from ase.calculators.emt import EMT
    from gpr_optim import GaussianProcess
    from gpr_optim.dimer import GPDimer

    gp = GaussianProcess(uncertainty="map")
    dimer = GPDimer(_cu2(), oracle=EMT(), gp=gp)
    dimer.run(fmax=0.05, steps=200)
    assert dimer.oracle_calls > 0
    assert gp.n_observations > 0
