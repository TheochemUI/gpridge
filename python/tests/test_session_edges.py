# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""GPNEBSession and the GPNEB facade: constructors, steps and result transfer.

The compiled NEB loops are replaced by stand-ins that return a fixed result,
so each test checks how the session and the facade carry options in and
results out.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

import gpridge._core  # noqa: E402,F401

pytest.importorskip("ase")

from ase import Atoms
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms, FixCartesian

import gpridge._core as core
from gpridge.ase_bridge import images_from_endpoints
from gpridge.gp import GaussianProcess
from gpridge.neb import GPNEB
from gpridge.session import GPNEBSession, map_acquisition


def _cu2(separation):
    return Atoms("Cu2", positions=[[0, 0, 0], [separation, 0, 0]])


def _images(n=2):
    return images_from_endpoints(_cu2(2.4), _cu2(2.8), n, path_method="linear")


class FakeResult:
    """Fields of GPNEBResult that the session reads."""

    converged = True
    barrier_energy = 0.75
    oracle_calls = 11
    outer_iterations = 3
    max_energy_image = 1
    max_force_history = (0.4, 0.1)
    oracle_calls_endpoints = 2
    oracle_calls_initial = 3
    oracle_calls_outer = 5
    oracle_calls_validation = 1
    oracle_calls_to_convergence = 9

    def __init__(self, n_images):
        self.n_images = n_images

    def image_energies(self):
        return [0.1 * i for i in range(self.n_images)]

    def image_positions(self, i):
        return np.array([0.0, 0.0, 0.0, 2.4 + 0.1 * i, 0.0, 0.0])


@pytest.fixture
def fake_loops(monkeypatch):
    calls = {}

    def gp_neb(oracle, r0, r1, n_intermediate, *args, gp=None, init_data=None):
        del gp, init_data
        calls["gp_neb"] = n_intermediate
        return FakeResult(n_intermediate + 2)

    def run_ocineb(oracle, r0, r1, n_intermediate, *args, gp=None, init_data=None):
        del gp, init_data
        calls["run_ocineb"] = n_intermediate
        return types.SimpleNamespace(
            neb_result=FakeResult(n_intermediate + 2),
            dimer_oracle_calls=4,
            mmf_bursts=2,
        )

    monkeypatch.setattr(core, "gp_neb", gp_neb)
    monkeypatch.setattr(core, "run_ocineb", run_ocineb)
    return calls


def _session(**kwargs):
    return GPNEBSession(
        _images(), oracle=EMT(), gp=GaussianProcess(uncertainty="map"), **kwargs
    )


def test_acquisition_accepts_an_enum_member_name_and_rejects_the_rest():
    assert map_acquisition("MaxVariance") == core.AcquisitionType.MaxVariance
    assert map_acquisition("maxvariance") == core.AcquisitionType.MaxVariance
    assert map_acquisition("prioritycascade") == core.AcquisitionType.PriorityCascade
    with pytest.raises(ValueError, match="unknown acquisition"):
        map_acquisition("not-an-acquisition")


def test_prepare_passes_a_band_engine_to_the_configuration():
    engine = core.GPNEBConfig().band_engine
    prepared = _session().prepare(0.5, 2, band_engine=engine)
    assert prepared.gpneb_config.band_engine == engine


def test_prepare_carries_ase_fixatoms_into_the_native_neb_mask():
    session = _session()
    for image in session.images:
        image.set_constraint(FixAtoms(indices=[0]))
    prepared = session.prepare(0.5, 2)
    assert list(prepared.gpneb_config.moving_atoms) == [False, True]
    assert list(prepared.atoms_config.is_frozen[0]) == [
        int(core.FrozenAndMovingAtoms.FROZEN_ATOM),
        int(core.FrozenAndMovingAtoms.MOVING_ATOM),
    ]


@pytest.mark.parametrize("use_ocineb", [False, True])
def test_native_neb_keeps_ase_fixed_atoms_at_their_reference_positions(use_ocineb):
    session = _session(verbose=False)
    for image in session.images:
        image.set_constraint(FixAtoms(indices=[0]))
    session.compute(0.5, 2, use_ocineb=use_ocineb, fit_gp=False)
    assert session.result.oracle_calls >= 2
    for i, atoms in enumerate(session.images):
        positions = np.asarray(session.result.neb_result.image_positions(i)).reshape(
            -1, 3
        )
        np.testing.assert_array_equal(positions[0], [0, 0, 0])
        np.testing.assert_array_equal(atoms.positions, positions)


def test_native_neb_can_seed_a_fixed_band_from_full_ase_observations():
    session = _session(verbose=False)
    for image in session.images:
        image.set_constraint(FixAtoms(indices=[0]))
    seed = session.images[1].copy()
    seed.calc = EMT()
    session.gp.observe(seed)
    session.compute(0.5, 2, fit_gp=False)
    assert session.result.neb_result.prior_observations == 1
    np.testing.assert_array_equal(session.images[1].positions[0], seed.positions[0])


@pytest.mark.parametrize("mismatch", ["membership", "positions", "partial"])
def test_prepare_refuses_inconsistent_ase_constraints(mismatch):
    session = _session()
    for image in session.images:
        image.set_constraint(FixAtoms(indices=[0]))
    if mismatch == "membership":
        session.images[1].set_constraint(FixAtoms(indices=[1]))
        message = "same FixAtoms"
    elif mismatch == "positions":
        session.images[-1].positions[0, 1] = 0.1
        message = "positions of fixed atoms"
    else:
        session.images[1].set_constraint(FixCartesian(0, mask=(True, False, False)))
        message = "FixCartesian.*FixAtoms"
    with pytest.raises(ValueError, match=message):
        session.prepare(0.5, 2)


def test_compute_runs_the_plain_loop_without_ocineb(fake_loops):
    session = _session()
    converged = session.compute(0.5, 2, use_ocineb=False)
    assert converged is True
    assert fake_loops == {"gp_neb": 2}
    assert session.result.dimer_oracle_calls == 0
    assert session.result.mmf_bursts == 0
    assert session.result.barrier_eV == 0.75
    np.testing.assert_allclose(session.images[1].get_positions()[1], [2.5, 0, 0])
    assert session.images[1].info["energy"] == pytest.approx(0.1)


def test_compute_runs_ocineb_by_default_and_keeps_its_counts(fake_loops):
    session = _session()
    session.compute(0.5, 2, apply=False)
    assert fake_loops == {"run_ocineb": 2}
    assert session.result.dimer_oracle_calls == 4
    assert session.result.mmf_bursts == 2
    assert session.result.max_force_history == [0.4, 0.1]


def test_apply_needs_a_result_and_then_writes_the_images(fake_loops):
    session = _session()
    with pytest.raises(RuntimeError, match="needs a compute"):
        session.apply()
    session.compute(0.5, 2, apply=False)
    session.apply()
    assert session.images[2].info["energy"] == pytest.approx(0.2)
    session.apply(FakeResult(4))


def test_run_is_prepare_compute_and_apply(fake_loops):
    session = _session()
    assert session.run(fmax=0.5, steps=2, use_ocineb=False) is True
    assert session.images[3].info["is_endpoint"] is True


def test_to_gpneb_carries_options_and_result(fake_loops):
    session = _session(spring_constant=3.0, acquisition="ucb")
    cold = session.to_gpneb()
    assert isinstance(cold, GPNEB)
    assert cold.spring_constant == 3.0
    session.compute(0.5, 2, apply=False)
    warm = session.to_gpneb()
    assert warm.converged is True
    assert warm.barrier_eV == 0.75
    assert warm.dimer_oracle_calls == 4
    assert warm.max_force_history == [0.4, 0.1]


def test_facade_pulls_nothing_before_a_result_exists():
    neb = GPNEB(_images(), oracle=EMT(), gp=GaussianProcess(uncertainty="map"))
    neb._pull_session_result()
    assert neb.converged is False
    assert np.isnan(neb.barrier_eV)


def test_facade_run_returns_the_session_result(fake_loops):
    neb = GPNEB(_images(), oracle=EMT(), gp=GaussianProcess(uncertainty="map"))
    assert neb.run(fmax=0.5, steps=2, band_engine=core.GPNEBConfig().band_engine)
    assert neb.barrier_eV == 0.75


def test_facade_builds_from_endpoints(fake_loops):
    gp = GaussianProcess(uncertainty="map")
    neb = GPNEB.from_endpoints(
        _cu2(2.4), _cu2(2.8), 2, oracle=EMT(), gp=gp, path_method="linear"
    )
    assert neb.n_images == 4


class MatterEndpoint:
    def __init__(self, separation):
        self.positions = np.array([[0.0, 0.0, 0.0], [separation, 0.0, 0.0]])
        self.atomic_numbers = np.array([29, 29])


def test_session_from_matters_builds_images_and_needs_a_calculator():
    gp = GaussianProcess(uncertainty="map")
    session = GPNEBSession.from_matters(
        MatterEndpoint(2.4),
        MatterEndpoint(2.8),
        2,
        oracle=EMT(),
        gp=gp,
        path_method="linear",
    )
    assert len(session.images) == 4
    via_calculator = GPNEBSession.from_matters(
        MatterEndpoint(2.4),
        MatterEndpoint(2.8),
        2,
        gp=gp,
        calculator=EMT(),
        path_method="linear",
    )
    assert via_calculator.oracle is not None
    with pytest.raises(ValueError, match="requires oracle="):
        GPNEBSession.from_matters(
            MatterEndpoint(2.4), MatterEndpoint(2.8), 2, gp=gp, path_method="linear"
        )
    with pytest.raises(TypeError, match="requires an ASE Calculator"):
        GPNEBSession.from_matters(
            MatterEndpoint(2.4),
            MatterEndpoint(2.8),
            2,
            gp=gp,
            oracle=lambda positions: (0.0, positions),
            path_method="linear",
        )


def test_facade_builds_from_matters():
    gp = GaussianProcess(uncertainty="map")
    neb = GPNEB.from_matters(
        MatterEndpoint(2.4),
        MatterEndpoint(2.8),
        2,
        oracle=EMT(),
        gp=gp,
        path_method="linear",
    )
    assert neb.n_images == 4
