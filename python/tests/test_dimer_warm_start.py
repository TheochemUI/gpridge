"""A GPDimer that starts from a GPNEB band reuses the band's measurements.

The GP that GPNEB filled carries the climbing-image data, so a dimer that
starts at the climbing image finds the saddle with its first oracle call.
The default force-stop certificate is Cartesian: one displacement either
side of the midpoint along each coordinate, so the search costs one call
and the certificate 2 * 3 * n_atoms more. ``vibrational_stencil="vibrational"``
measures only the bond stretch of this linear pair, 2 * (3N - 5), and can
call a borderline mode resolved where the full stencil leaves it unresolved.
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


def _warm_band(fmax):
    from gpridge import GaussianProcess, GPNEB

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
    return gp, band


def test_warm_dimer_stops_on_its_first_call_and_spends_the_rest_on_the_certificate():
    from gpridge import GPDimer

    fmax = 0.05
    gp, band = _warm_band(fmax)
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


def test_warm_dimer_vibrational_stencil_counts_the_bond_stretch():
    from gpridge import GPDimer

    fmax = 0.05
    gp, band = _warm_band(fmax)
    observations = gp.n_observations

    oracle = RecordingDoubleWell()
    dimer = GPDimer(
        band.images[band.max_energy_image],
        oracle=oracle,
        gp=gp,
        verbose=False,
        vibrational_stencil="vibrational",
    )
    assert dimer.run(fmax=fmax, steps=100)
    assert dimer.termination_reason == "force_converged"

    n_vibrations = 3 * len(oracle.positions[0]) - 5
    assert dimer.oracle_calls == len(oracle.positions)
    assert dimer.oracle_calls == 1 + 2 * n_vibrations
    assert gp.n_observations - observations == dimer.oracle_calls

    # Each displacement stretches the bond: equal masses keep the centre
    # of mass, and the atoms move along the bond, so nothing rotates.
    centre = oracle.positions[0]
    bond = (centre[1] - centre[0]) / np.linalg.norm(centre[1] - centre[0])
    displacements = [geometry - centre for geometry in oracle.positions[1:]]
    for delta in displacements:
        assert np.linalg.norm(delta) > 0.0
        assert np.allclose(delta.sum(axis=0), 0.0, atol=1e-12)
        assert np.allclose(np.cross(delta, bond), 0.0, atol=1e-12)
    assert np.allclose(displacements[0], -displacements[1], atol=1e-12)


def test_warm_dimer_use_sella_internal_flag_converges():
    from gpridge import GPDimer
    from gpridge._core import AtomicDimer

    raw_dimer = AtomicDimer()
    assert not raw_dimer.get_use_sella_internal()
    raw_dimer.set_use_sella_internal(True)
    assert raw_dimer.get_use_sella_internal()

    fmax = 0.05
    gp, _band = _warm_band(fmax)

    oracle = RecordingDoubleWell()
    displaced = _pair(1.42)
    dimer = GPDimer(
        displaced,
        oracle=oracle,
        gp=gp,
        verbose=False,
        use_sella_internal=True,
        vibrational_stencil="vibrational",
    )
    assert dimer.run(fmax=fmax, steps=100)
    assert dimer.termination_reason == "force_converged"
    final_distance = float(
        np.linalg.norm(dimer.atoms.positions[1] - dimer.atoms.positions[0])
    )
    assert abs(final_distance - 1.5) < 0.05


def test_warm_dimer_lanczos_stencil_certifies_saddle():
    from gpridge import GPDimer, VibrationalStencil
    from gpridge._core import AtomicDimer

    raw_dimer = AtomicDimer()
    raw_dimer.set_vibrational_stencil(VibrationalStencil.Lanczos)
    raw_dimer.set_vibrational_stencil("lanczos")

    fmax = 0.05
    gp, band = _warm_band(fmax)
    observations = gp.n_observations

    oracle = RecordingDoubleWell()
    dimer = GPDimer(
        band.images[band.max_energy_image],
        oracle=oracle,
        gp=gp,
        verbose=False,
        vibrational_stencil="lanczos",
    )
    assert dimer.run(fmax=fmax, steps=100)
    assert dimer.termination_reason == "force_converged"
    assert dimer.oracle_calls == len(oracle.positions)
    assert gp.n_observations - observations == dimer.oracle_calls
