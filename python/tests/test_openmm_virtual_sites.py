# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Virtual-site coordinates in the OpenMM oracle.

Particle 1 is a virtual site at the parent coordinate plus 0.5 nm on x.
Its mass is 0, so the oracle restores it to the reference coordinate
before calling the context. ``computeVirtualSites`` then places it at
the parent's new coordinate plus 0.5 nm. The energy is ``x^2`` of that
site, in kJ/mol when x is in nm. A read taken before the recompute uses
the restored 0.5 nm coordinate and a different energy.

"""

from __future__ import annotations

import unittest

import numpy as np

from gpr_optim.integrations.openmm_oracle import OpenMMOracle
from gpr_optim.integrations.units import KJ_NM, energy_to_eV, forces_to_eV_per_A

_OFFSET_NM = np.array([0.5, 0.0, 0.0], dtype=np.float64)
_PARENT_NM = 1.0
_STALE_SITE_NM = 0.5
_UPDATED_SITE_NM = _PARENT_NM + _OFFSET_NM[0]


class _Quantity:
    def __init__(self, value, unit):
        self.value = value
        self.unit = unit

    def value_in_unit(self, unit):
        return self.value


class _Token:
    def __init__(self, name):
        self.name = name

    def __truediv__(self, other):
        return _Token(self.name + "/" + other.name)


class _Units:
    def __init__(self):
        self.nanometer = _Token("nanometer")
        self.kilojoules_per_mole = _Token("kJ/mol")

    def Quantity(self, value, unit):
        return _Quantity(np.array(value, dtype=np.float64, copy=True), unit)


class ParentVirtualContext:
    """Parent plus one virtual site, with an energy that depends on the site."""

    def __init__(self):
        self.calls = []
        self.coordinates = np.array(
            [[0.0, 0.0, 0.0], [_STALE_SITE_NM, 0.0, 0.0]], dtype=np.float64
        )
        self.received = None

    def getSystem(self):
        return self

    def getNumParticles(self):
        return 2

    def getParticleMass(self, index):
        return (12.0, 0.0)[index]

    def usesPeriodicBoundaryConditions(self):
        return False

    def getState(self, **kwargs):
        self.calls.append(("getState", dict(kwargs)))
        return self

    def getPositions(self, asNumpy=False):
        return _Quantity(self.coordinates.copy(), None)

    def setPositions(self, positions):
        self.calls.append(("setPositions", {}))
        self.received = np.array(positions.value, dtype=np.float64, copy=True)
        self.coordinates = self.received.copy()

    def computeVirtualSites(self):
        self.calls.append(("computeVirtualSites", {}))
        self.coordinates[1] = self.coordinates[0] + _OFFSET_NM

    def applyConstraints(self, tolerance):
        self.calls.append(("applyConstraints", {"tol": tolerance}))

    def step(self, count):
        self.calls.append(("step", {"count": count}))

    def getPotentialEnergy(self):
        site_x = float(self.coordinates[1, 0])
        return _Quantity(site_x * site_x, None)

    def getForces(self, asNumpy=False):
        site_x = float(self.coordinates[1, 0])
        # Both rows are nonzero. The oracle still reports zero on the
        # massless virtual site.
        force = np.array(
            [[-2.0 * site_x, 0.0, 0.0], [-2.0 * site_x, 0.0, 0.0]],
            dtype=np.float64,
        )
        return _Quantity(force, None)

    def getPeriodicBoxVectors(self):
        return (
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        )


class VirtualSiteRegressionTest(unittest.TestCase):
    def test_moved_parent_uses_recomputed_site_energy_and_force(self):
        context = ParentVirtualContext()
        oracle = OpenMMOracle.from_context(
            context,
            (8, 1),
            unit_module=_Units(),
        )
        self.assertEqual(list(oracle.fixed), [False, True])
        context.calls.clear()
        incoming = np.array(
            [[_PARENT_NM * 10.0, 0.0, 0.0], [9.9, 0.0, 0.0]],
            dtype=np.float64,
        )
        evaluation = oracle.evaluate(incoming)

        self.assertTrue(np.array_equal(context.received[0], [_PARENT_NM, 0.0, 0.0]))
        self.assertTrue(np.array_equal(context.received[1], [_STALE_SITE_NM, 0.0, 0.0]))
        self.assertEqual(float(context.coordinates[1, 0]), _UPDATED_SITE_NM)
        updated_energy_kj = _UPDATED_SITE_NM * _UPDATED_SITE_NM
        stale_energy_kj = _STALE_SITE_NM * _STALE_SITE_NM
        self.assertEqual(evaluation.energy_eV, energy_to_eV(updated_energy_kj, KJ_NM))
        self.assertNotEqual(evaluation.energy_eV, energy_to_eV(stale_energy_kj, KJ_NM))
        expected_parent = forces_to_eV_per_A(
            [[-2.0 * _UPDATED_SITE_NM, 0.0, 0.0]], KJ_NM
        )
        self.assertTrue(
            np.array_equal(evaluation.forces_eV_per_A[0], expected_parent[0])
        )
        self.assertEqual(evaluation.forces_eV_per_A[1, 0], 0.0)
        self.assertEqual(evaluation.gradient_eV_per_A[1, 0], 0.0)
        self.assertEqual(
            context.calls,
            [
                ("setPositions", {}),
                ("computeVirtualSites", {}),
                ("getState", {"energy": True, "forces": True}),
            ],
        )
        self.assertNotIn("applyConstraints", [name for name, _payload in context.calls])
        self.assertNotIn("step", [name for name, _payload in context.calls])


if __name__ == "__main__":
    unittest.main()
