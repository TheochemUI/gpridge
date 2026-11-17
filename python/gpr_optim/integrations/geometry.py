# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Cartesian layout shared by the optional oracles.

Atom ``i`` occupies coordinates ``3i``, ``3i+1``, and ``3i+2`` in
``x, y, z`` order. A cell is three row vectors ``a, b, c`` in Angstrom.
The C force callback stores that cell as nine row-major doubles.
An isolated system has no cell. A zero matrix is not a cell.

Two cells name the same box when every component differs by at most
``CELL_MATCH_A`` Angstrom. Fixed atoms are restored to the reference
coordinates before an engine sees them, and their reported force is
then set to zero.
"""

from __future__ import annotations

import numpy as np

from gpr_optim.integrations.errors import GeometryError

CELL_MATCH_A = 1e-8


def as_atomic_numbers(values, n_atoms: int) -> np.ndarray:
    """Return a copy of ``n_atoms`` positive atomic numbers."""

    numbers = np.array(values, dtype=np.int32, copy=True).reshape(-1)
    if numbers.shape != (n_atoms,):
        raise GeometryError(
            f"atomic numbers have length {numbers.size}; expected {n_atoms}"
        )
    if np.any(numbers < 1):
        raise GeometryError("atomic numbers are positive integers")
    return numbers


def as_mask(fixed, n_atoms: int) -> np.ndarray:
    """Return a boolean mask of length ``n_atoms``.

    ``None`` freezes nothing. A boolean array is a mask. An integer
    array is a list of atom indices.
    """

    if fixed is None:
        return np.zeros(n_atoms, dtype=bool)
    values = np.array(fixed, copy=True)
    if values.dtype == bool:
        if values.shape != (n_atoms,):
            raise GeometryError(
                f"fixed mask has shape {values.shape}; expected ({n_atoms},)"
            )
        return values.reshape(n_atoms)
    indices = values.astype(np.int64, copy=False).reshape(-1)
    mask = np.zeros(n_atoms, dtype=bool)
    for index in indices:
        if index < 0 or index >= n_atoms:
            raise GeometryError(
                f"fixed atom index {int(index)} is outside 0..{n_atoms - 1}"
            )
        mask[int(index)] = True
    return mask


def normalize_positions(values, n_atoms: int) -> np.ndarray:
    """Copy positions into a contiguous ``(n_atoms, 3)`` array.

    The accepted layouts are ``(n_atoms, 3)`` and a flat ``(3*n_atoms,)``
    vector in ``x, y, z`` atom order. A ``(3, n_atoms)`` array is rejected
    so a column-major layout is not read as coordinates.
    """

    positions = np.array(values, dtype=np.float64, copy=True)
    if positions.shape == (n_atoms, 3):
        shaped = positions
    elif positions.shape == (3 * n_atoms,):
        shaped = positions.reshape(n_atoms, 3)
    else:
        raise GeometryError(
            f"positions have shape {positions.shape}; expected "
            f"({n_atoms}, 3) or ({3 * n_atoms},) in x, y, z atom order"
        )
    if not np.all(np.isfinite(shaped)):
        raise GeometryError("positions contain a non-finite component")
    return np.ascontiguousarray(shaped)


def as_cell(cell) -> np.ndarray | None:
    """Copy a ``(3, 3)`` cell in Angstrom, or return ``None``."""

    if cell is None:
        return None
    rows = np.array(cell, dtype=np.float64, copy=True).reshape(3, 3)
    if not np.all(np.isfinite(rows)):
        raise GeometryError("the cell contains a non-finite component")
    for axis, row in enumerate(rows):
        if float(np.dot(row, row)) == 0.0:
            raise GeometryError(
                f"cell vector {axis} has zero length; an isolated system uses no cell"
            )
    return np.ascontiguousarray(rows)


def as_pbc(pbc, cell: np.ndarray | None) -> np.ndarray:
    """Return three periodicity flags.

    With no cell, every flag is false. With a cell and ``pbc is None``,
    every flag is true.
    """

    if cell is None:
        if pbc is None:
            return np.zeros(3, dtype=bool)
        flags = np.array(pbc, dtype=bool, copy=True).reshape(-1)
        if flags.shape != (3,):
            raise GeometryError("pbc has three flags")
        if bool(np.any(flags)):
            raise GeometryError("periodic flags require a cell")
        return flags
    if pbc is None:
        return np.ones(3, dtype=bool)
    flags = np.array(pbc, dtype=bool, copy=True).reshape(-1)
    if flags.shape != (3,):
        raise GeometryError("pbc has three flags")
    return flags


def cells_match(left: np.ndarray | None, right: np.ndarray | None) -> bool:
    """True when both cells are absent or every component is within tolerance."""

    if left is None or right is None:
        return left is None and right is None
    return float(np.max(np.abs(left - right))) <= CELL_MATCH_A


def restore_fixed_positions(
    positions: np.ndarray, reference: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Write reference coordinates onto the fixed rows of ``positions``."""

    if np.any(mask):
        positions[mask] = reference[mask]
    return positions


def zero_fixed_components(forces: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Set the force rows of fixed atoms to zero."""

    if np.any(mask):
        forces[mask] = 0.0
    return forces


def cell_to_box9(cell: np.ndarray) -> np.ndarray:
    """Pack a cell as nine row-major doubles."""

    return np.array(cell, dtype=np.float64, copy=True).reshape(3, 3).reshape(9)


def cell_and_pbc_from_atoms(atoms):
    """Return ``(cell_A or None, pbc)`` from an atoms-like object.

    All-false periodicity is an isolated system, including a cell array
    that is present and zero. A periodic object supplies a ``(3, 3)``
    cell in Angstrom.
    """

    pbc = np.array(atoms.get_pbc(), dtype=bool, copy=True).reshape(-1)
    if pbc.shape != (3,):
        raise GeometryError("get_pbc() must return three flags")
    if not bool(np.any(pbc)):
        return None, np.zeros(3, dtype=bool)
    cell = as_cell(np.array(atoms.get_cell(), dtype=np.float64).reshape(3, 3))
    return cell, pbc


def cell_from_lammps_box(boxlo, boxhi, xy: float, yz: float, xz: float) -> np.ndarray:
    """Build the LAMMPS triclinic cell, rows ``a, b, c``, in Angstrom.

    LAMMPS stores the box as ``boxlo``, ``boxhi``, and the tilt factors
    ``xy``, ``yz``, and ``xz``. The rows are
    ``(xhi-xlo, 0, 0)``, ``(xy, yhi-ylo, 0)``, and ``(xz, yz, zhi-zlo)``.
    """

    xlo, ylo, zlo = (float(boxlo[0]), float(boxlo[1]), float(boxlo[2]))
    xhi, yhi, zhi = (float(boxhi[0]), float(boxhi[1]), float(boxhi[2]))
    lengths = (xhi - xlo, yhi - ylo, zhi - zlo)
    if min(lengths) <= 0.0:
        raise GeometryError("LAMMPS box hi is not above lo on every axis")
    return np.array(
        [
            [lengths[0], 0.0, 0.0],
            [float(xy), lengths[1], 0.0],
            [float(xz), float(yz), lengths[2]],
        ],
        dtype=np.float64,
    )
