# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""The ctypes bridge against a real libgpr_engine.so.

These assert the behaviour the ABI promises rather than that the calls
return: a cold model must spend the oracle, a delegation must return
the oracle's own numbers, and the surface epoch must be monotone. They
run against GPR_ENGINE_LIBRARY or the library an installed wheel carries
inside the package; with neither the tests skip rather than pass
vacuously.
"""

import math
import os

import numpy as np
import pytest

from gpridge import engine as engine_module
from gpridge.engine import ActiveGPEngine

pytestmark = pytest.mark.skipif(
    not os.environ.get("GPR_ENGINE_LIBRARY")
    and not any(
        os.path.isfile(os.path.join(engine_module._PACKAGE_DIR, name))
        for name in engine_module._PACKAGED_NAMES
    ),
    reason="set GPR_ENGINE_LIBRARY to the built libgpr_engine.so",
)

BOX = np.eye(3) * 25.0


class MorseH2:
    """Two hydrogens on a Morse bond: smooth, cheap, exactly
    reproducible, so delegation decisions are the only variable."""

    De, a, re = 0.1, 1.7, 0.74

    def __init__(self):
        self.calls = 0

    def __call__(self, positions, atomic_numbers, box):
        self.calls += 1
        d = positions[1] - positions[0]
        r = float(np.linalg.norm(d))
        ex = math.exp(-self.a * (r - self.re))
        energy = self.De * (1.0 - ex) ** 2
        forces = np.zeros((2, 3))
        if r > 1e-12:
            dEdr = 2.0 * self.De * self.a * ex * (1.0 - ex)
            u = d / r
            forces[0] = dEdr * u
            forces[1] = -dEdr * u
        return energy, forces


def geometry(r):
    return np.array([[0.0, 0.0, 0.0], [r, 0.0, 0.0]])


def test_cold_model_spends_the_oracle_and_returns_its_numbers():
    oracle = MorseH2()
    engine = ActiveGPEngine(oracle)
    try:
        energy, forces, variance = engine.force(geometry(0.74), [1, 1], BOX)
        # Nothing is known yet, so the answer must be ground truth.
        assert oracle.calls == 1
        assert variance == pytest.approx(0.0)
        # Morse minimum sits at re, so the energy is zero there and the
        # forces vanish -- the oracle's own values, not a smoothed GP mean.
        assert energy == pytest.approx(0.0, abs=1e-12)
        assert np.allclose(forces, 0.0, atol=1e-10)
    finally:
        engine.close()


def test_repeated_geometry_stops_costing_the_oracle():
    oracle = MorseH2()
    engine = ActiveGPEngine(oracle)
    try:
        for _ in range(4):
            engine.force(geometry(0.74), [1, 1], BOX)
        # The first call must delegate; the model has that row
        # afterwards, so the rest must not all delegate too.
        assert oracle.calls < 4
    finally:
        engine.close()


def test_model_state_is_monotone():
    oracle = MorseH2()
    engine = ActiveGPEngine(oracle)
    try:
        seen = [engine.model_state]
        for r in (0.70, 0.78, 0.86):
            engine.force(geometry(r), [1, 1], BOX)
            seen.append(engine.model_state)
        assert all(b >= a for a, b in zip(seen, seen[1:])), seen
        assert seen[-1] > seen[0]
    finally:
        engine.close()


def test_explicit_boundary_retains_the_posterior_between_evaluations():
    oracle = MorseH2()
    engine = ActiveGPEngine(oracle)
    try:
        initial = engine.model_state
        engine.force(geometry(0.70), [1, 1], BOX, incorporate=False)
        engine.force(geometry(0.78), [1, 1], BOX, incorporate=False)
        assert oracle.calls == 2
        assert engine.model_state == initial
        engine.incorporate()
        fitted = engine.model_state
        assert fitted > initial
        assert engine.model_updates == fitted
        engine.incorporate()
        assert engine.model_state == fitted
    finally:
        engine.close()


class HydrogenMolecule(MorseH2):
    """The well of the molecule, 4.5 eV deep: the forces of the rows
    stand far above the noise of the default model."""

    De, a = 4.5, 1.94


@pytest.mark.parametrize(
    ("settings", "calls"),
    [
        ({}, 4),
        # A caller that sets one value gets the engine's own for the rest.
        ({"refit_training_revisions": 5}, 4),
        # A bound at the gate refuses what the gate asks for, so the last
        # geometry is asked for twice.
        ({"sigma_hi_factor": 1.0}, 5),
    ],
)
def test_an_answer_of_the_oracle_is_learned_unless_a_bound_refuses_it(settings, calls):
    oracle = HydrogenMolecule()
    engine = ActiveGPEngine(oracle, **settings)
    try:
        for r in (0.70, 0.80, 0.90, 1.60, 1.60):
            engine.force(geometry(r), [1, 1], BOX)
        assert oracle.calls == calls
    finally:
        engine.close()


def test_oracle_failure_reaches_the_caller():
    class Broken(MorseH2):
        def __call__(self, *args):
            raise RuntimeError("oracle down")

    engine = ActiveGPEngine(Broken())
    try:
        # A cold model must delegate, and a failed delegation is a
        # reported failure rather than a silently fabricated answer.
        with pytest.raises(RuntimeError):
            engine.force(geometry(0.74), [1, 1], BOX)
    finally:
        engine.close()
