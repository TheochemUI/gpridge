"""A GPDimer that starts from a GPNEB band reuses the band's measurements.

The GP that GPNEB filled carries the climbing-image data, so a dimer that
starts at the climbing image finds the saddle with its first oracle call.
Since 74641d1c6 a force stop is also certified: the Cartesian index stencil
(one displacement either side of the midpoint along each coordinate) is
measured at the stopped midpoint and counts as oracle calls. The search
itself therefore costs one call and the certificate 2 * 3 * n_atoms more.
"""

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase import Atoms  # noqa: E402
from ase.calculators.calculator import Calculator, all_changes  # noqa: E402


class RecordingDoubleWell(Calculator):
    """V(r) = a (r - r1)^2 (r - r2)^2 on two atoms, saddle at r = 1.5."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, a=4.0, r1=1.0, r2=2.0, **kwargs):
        super().__init__(**kwargs)
        self.a, self.r1, self.r2 = a, r1, r2
        self.positions = []
        self.fmax = []

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        d = atoms.positions[1] - atoms.positions[0]
        r = np.linalg.norm(d)
        u = (r - self.r1) * (r - self.r2)
        dv = 2.0 * self.a * u * (2.0 * r - self.r1 - self.r2)
        f1 = -dv * d / r
        forces = np.array([-f1, f1])
        self.results["energy"] = self.a * u * u
        self.results["forces"] = forces
        self.positions.append(atoms.positions.copy())
        self.fmax.append(float(np.max(np.linalg.norm(forces, axis=1))))


def _pair(distance):
    return Atoms(
        "H2",
        positions=[[0, 0, 0], [distance, 0, 0]],
        cell=[10, 10, 10],
        pbc=False,
    )


def test_warm_dimer_stops_on_its_first_call_and_spends_the_rest_on_the_certificate():
    from gpr_optim import GaussianProcess, GPDimer, GPNEB

    fmax = 0.05
    gp = GaussianProcess(uncertainty="map")
    band = GPNEB(
        [_pair(1.0)] + [_pair(1.0) for _ in range(5)] + [_pair(2.0)],
        oracle=RecordingDoubleWell(),
        gp=gp,
        climb=True,
        verbose=False,
    )
    band.interpolate("linear")
    assert band.run(fmax=fmax, steps=100)
    observations = gp.n_observations

    oracle = RecordingDoubleWell()
    dimer = GPDimer(
        band.images[band.max_energy_image], oracle=oracle, gp=gp, verbose=False
    )
    assert dimer.warm_started
    assert dimer.run(fmax=fmax, steps=100)
    assert dimer.termination_reason == "force_converged"

    n_coordinates = 3 * len(oracle.positions[0])
    assert dimer.oracle_calls == len(oracle.positions)
    assert oracle.fmax[0] < fmax
    assert dimer.oracle_calls == 1 + 2 * n_coordinates
    assert gp.n_observations - observations == dimer.oracle_calls

    centre = oracle.positions[0].ravel()
    for geometry in oracle.positions[1:]:
        changed = np.flatnonzero(geometry.ravel() != centre)
        assert changed.size == 1
