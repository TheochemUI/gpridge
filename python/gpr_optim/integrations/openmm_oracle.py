# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""OpenMM ``Context`` as a GPRidge oracle.

OpenMM measures positions in nanometres, energy in kJ/mol, and forces
in kJ/mol/nm. The context already holds a ``System`` and an
``Integrator``. Each evaluation sets positions, recomputes virtual sites,
and reads ``getState(energy=True, forces=True)``. It does not call
``step`` or ``applyConstraints``.

The gradient is the derivative of the energy ``getState`` reports.
Holonomic constraints are not projected. A particle whose mass is
exactly 0 is fixed, which is how OpenMM tells an integrator to leave
a particle in place, and it is added to the caller's fixed mask.
Virtual-site coordinates follow their parent particles; their force
contributions are distributed to those parents by OpenMM.

When ``System.usesPeriodicBoundaryConditions()`` is false, the oracle
cell is absent. The context is not closed by this class: ``Context``
has no close method. The caller keeps it alive until ``Oracle.close``.
"""

from __future__ import annotations

import numpy as np

from gpr_optim.integrations.geometry import as_atomic_numbers, as_cell, as_mask
from gpr_optim.integrations.oracle import Oracle
from gpr_optim.integrations.units import (
    KJ_NM,
    energy_to_eV,
    forces_to_eV_per_A,
    positions_from_A,
    positions_to_A,
)


class OpenMMOracle(Oracle):
    """Single-point energy and forces from one OpenMM context."""

    def __init__(self, reader, **kwargs):
        super().__init__(**kwargs)
        self._reader = reader

    @classmethod
    def from_context(
        cls,
        context,
        atomic_numbers,
        *,
        fixed=None,
        reference_positions_A=None,
        unit_module=None,
    ) -> "OpenMMOracle":
        """Bind a live ``openmm.Context``.

        ``unit_module`` defaults to ``openmm.unit`` and is imported only
        on this path.
        """

        if unit_module is None:
            import openmm.unit as unit_module
        reader = _ContextReader(context, unit_module)
        return cls.from_reader(
            reader,
            atomic_numbers,
            fixed=fixed,
            reference_positions_A=reference_positions_A,
        )

    @classmethod
    def from_reader(
        cls,
        reader,
        atomic_numbers,
        *,
        fixed=None,
        reference_positions_A=None,
    ) -> "OpenMMOracle":
        """Bind a reader that already speaks nanometres and kJ/mol."""

        n_atoms = int(reader.particle_count())
        numbers = as_atomic_numbers(atomic_numbers, n_atoms)
        masses = np.asarray(reader.masses_amu(), dtype=np.float64).reshape(n_atoms)
        mask = as_mask(fixed, n_atoms)
        mask[np.flatnonzero(masses == 0.0)] = True
        if reader.uses_periodic_boundary_conditions():
            cell = as_cell(positions_to_A(reader.cell_nm(), KJ_NM))
            pbc = (True, True, True)
        else:
            cell = None
            pbc = (False, False, False)
        if reference_positions_A is None:
            reference = positions_to_A(reader.positions_nm(), KJ_NM)
        else:
            reference = reference_positions_A
        return cls(
            reader,
            atomic_numbers=numbers,
            reference_positions_A=reference,
            fixed=mask,
            cell_A=cell,
            pbc=pbc,
        )

    def _energy_and_forces(self, positions_A: np.ndarray):
        self._reader.set_positions_nm(positions_from_A(positions_A, KJ_NM))
        energy_kj, forces_kj_nm = self._reader.energy_and_forces()
        return (
            energy_to_eV(energy_kj, KJ_NM),
            forces_to_eV_per_A(forces_kj_nm, KJ_NM).reshape(self.n_atoms, 3),
        )


class _ContextReader:
    """OpenMM calls used by :class:`OpenMMOracle`."""

    def __init__(self, context, units):
        self._context = context
        self._units = units

    def particle_count(self) -> int:
        return int(self._context.getSystem().getNumParticles())

    def masses_amu(self) -> np.ndarray:
        system = self._context.getSystem()
        count = int(system.getNumParticles())
        masses = [system.getParticleMass(index) for index in range(count)]
        return np.array(
            [
                mass.value_in_unit(self._units.dalton)
                if hasattr(mass, "value_in_unit")
                else float(mass)
                for mass in masses
            ],
            dtype=np.float64,
        )

    def uses_periodic_boundary_conditions(self) -> bool:
        return bool(self._context.getSystem().usesPeriodicBoundaryConditions())

    def cell_nm(self) -> np.ndarray:
        state = self._context.getState()
        rows = [
            _vector_nm(vector, self._units) for vector in state.getPeriodicBoxVectors()
        ]
        return np.array(rows, dtype=np.float64).reshape(3, 3)

    def positions_nm(self) -> np.ndarray:
        state = self._context.getState(positions=True)
        return _quantity_array(
            state.getPositions(asNumpy=True), self._units.nanometer
        ).reshape(-1, 3)

    def set_positions_nm(self, positions_nm: np.ndarray) -> None:
        quantity = self._units.Quantity(
            np.ascontiguousarray(positions_nm, dtype=np.float64),
            self._units.nanometer,
        )
        self._context.setPositions(quantity)
        self._context.computeVirtualSites()

    def energy_and_forces(self):
        state = self._context.getState(energy=True, forces=True)
        energy = state.getPotentialEnergy().value_in_unit(
            self._units.kilojoules_per_mole
        )
        force_unit = self._units.kilojoules_per_mole / self._units.nanometer
        forces = _quantity_array(state.getForces(asNumpy=True), force_unit)
        return float(energy), forces.reshape(-1, 3)


def _quantity_array(quantity, unit) -> np.ndarray:
    if hasattr(quantity, "value_in_unit"):
        quantity = quantity.value_in_unit(unit)
    return np.array(quantity, dtype=np.float64, copy=True)


def _vector_nm(vector, units) -> np.ndarray:
    if hasattr(vector, "value_in_unit"):
        vector = vector.value_in_unit(units.nanometer)
    return np.array(
        [float(vector[0]), float(vector[1]), float(vector[2])], dtype=np.float64
    )
