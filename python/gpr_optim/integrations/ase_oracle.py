# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""ASE atoms and calculators as a GPRidge oracle.

ASE positions are Angstrom, ``get_potential_energy`` is eV, and
``get_forces`` is eV/Angstrom. A ``FixAtoms`` constraint freezes every
Cartesian component of the listed atoms. Any other constraint is
rejected, because a partial freeze is not a GPRidge frozen atom.

The template is copied on each evaluation. The caller's atoms object
keeps the positions it had.
"""

from __future__ import annotations

import numpy as np

from gpr_optim.integrations.errors import GeometryError
from gpr_optim.integrations.geometry import cell_and_pbc_from_atoms
from gpr_optim.integrations.oracle import Oracle


def fixed_mask_from_constraints(constraints, n_atoms: int) -> np.ndarray:
    """Read a full-atom freeze from ``FixAtoms`` constraints."""

    mask = np.zeros(n_atoms, dtype=bool)
    for constraint in constraints:
        if not any(cls.__name__ == "FixAtoms" for cls in type(constraint).__mro__):
            raise GeometryError(
                f"{type(constraint).__name__} is not a full-atom freeze; "
                "use FixAtoms for atoms that must stay fixed"
            )
        indices = np.array(constraint.get_indices(), dtype=np.int64, copy=True).reshape(
            -1
        )
        for index in indices:
            if index < 0 or index >= n_atoms:
                raise GeometryError(
                    f"FixAtoms index {int(index)} is outside 0..{n_atoms - 1}"
                )
            mask[int(index)] = True
    return mask


class ASEOracle(Oracle):
    """Evaluate an existing calculator on copies of an atoms template."""

    def __init__(self, template, calculator, **kwargs):
        super().__init__(**kwargs)
        self._template = template.copy()
        self._calculator = calculator

    @classmethod
    def from_calculator(cls, atoms, calculator) -> "ASEOracle":
        """Bind ``calculator`` to the geometry currently stored on ``atoms``."""

        n_atoms = len(atoms)
        cell, pbc = cell_and_pbc_from_atoms(atoms)
        return cls(
            atoms,
            calculator,
            atomic_numbers=np.asarray(atoms.get_atomic_numbers()),
            reference_positions_A=np.asarray(atoms.get_positions(), dtype=np.float64),
            fixed=fixed_mask_from_constraints(
                getattr(atoms, "constraints", ()), n_atoms
            ),
            cell_A=cell,
            pbc=pbc,
        )

    def _energy_and_forces(self, positions_A: np.ndarray):
        atoms = self._template.copy()
        atoms.set_positions(positions_A)
        if hasattr(atoms, "calc"):
            atoms.calc = self._calculator
        energy = self._calculator.get_potential_energy(atoms)
        forces = self._calculator.get_forces(atoms)
        return energy, forces
