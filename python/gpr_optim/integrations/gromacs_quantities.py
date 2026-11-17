# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Caller-supplied GROMACS quantities as a GPRidge oracle.

GROMACS positions are nanometres, energies are kJ/mol, and forces are
kJ/mol/nm. ``GromacsQuantityOracle`` converts one callable that already
returns those quantities::

    evaluate(positions_nm, cell_nm) -> (energy_kJ_mol, forces_kJ_mol_nm)

``cell_nm`` is a ``(3, 3)`` array, or ``None`` when the oracle has no
cell. The callable is invoked with fixed atoms already restored, in
nanometres.

This class does not start ``gmx``, does not import ``gmxapi``, and does
not read a ``.tpr``. The caller is responsible for
evaluating the requested geometry and returning both energy and Cartesian
forces. A workflow using ``mdrun -rerun`` must request and extract the
forces as well as the energy.
"""

from __future__ import annotations

import numpy as np

from gpr_optim.integrations.oracle import Oracle
from gpr_optim.integrations.units import (
    KJ_NM,
    energy_to_eV,
    forces_to_eV_per_A,
    positions_from_A,
)


class GromacsQuantityOracle(Oracle):
    """Convert one GROMACS-unit evaluation into the GPRidge oracle."""

    def __init__(self, evaluate, **kwargs):
        super().__init__(**kwargs)
        self._evaluate_kj = evaluate

    def _energy_and_forces(self, positions_A: np.ndarray):
        cell_nm = None if self._cell is None else positions_from_A(self._cell, KJ_NM)
        energy_kj, forces_kj_nm = self._evaluate_kj(
            positions_from_A(positions_A, KJ_NM), cell_nm
        )
        return (
            energy_to_eV(energy_kj, KJ_NM),
            forces_to_eV_per_A(forces_kj_nm, KJ_NM).reshape(self.n_atoms, 3),
        )
