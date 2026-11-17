# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""LAMMPS Python instance as a GPRidge oracle.

The instance has already executed its unit style, atom style, box,
pair style, and ``atom_modify map yes`` (or ``map array`` / ``map hash``).
This class does not read an input file. Each evaluation scatters
positions in the caller's atom order, runs the command ``run 0``, and
reads ``get_thermo("pe")`` plus forces.

``gather_atoms_subset`` and ``scatter_atoms_subset`` take ``dtype`` 1
(double) and ``count`` 3. The id list is the caller's atom order, so
LAMMPS ids do not have to be ``1..N`` and do not have to be consecutive.
The LAMMPS manual restricts these calls: an atom map is enabled, the
build is not ``-DLAMMPS_BIGBIG``, and the atom count fits in a signed
32-bit integer. Ids passed here are unique and inside that range.

``units metal`` is already eV and Angstrom. ``units real`` converts
kcal/mol and kcal/mol/Angstrom. Both styles measure length in Angstrom.
Other LAMMPS unit styles are rejected. A non-periodic box stays on
``container_A`` and is not sent as the GPRidge cell. A periodic box is
the triclinic cell with rows ``a, b, c``.

``owns`` defaults to false: ``close`` drops this oracle and leaves the
LAMMPS instance open. One instance serves one thread.
"""

from __future__ import annotations

import ctypes

import numpy as np

from gpr_optim.integrations.errors import EngineEvaluationError, GeometryError
from gpr_optim.integrations.geometry import (
    as_atomic_numbers,
    as_cell,
    as_mask,
    cell_from_lammps_box,
)
from gpr_optim.integrations.oracle import Oracle
from gpr_optim.integrations.units import (
    energy_to_eV,
    forces_to_eV_per_A,
    canonical_system,
    METAL,
    REAL,
)

_LAMMPS_DOUBLE = 1
_COMPONENTS = 3
_EVALUATION_COMMAND = "run 0"
_MAX_TAG = 2_147_483_647


class LammpsOracle(Oracle):
    """One serial LAMMPS instance, evaluated with ``run 0``."""

    def __init__(
        self,
        instance,
        *,
        atom_ids,
        units: str,
        container_A: np.ndarray,
        owns: bool = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._instance = instance
        self._ids = np.array(atom_ids, dtype=np.int32, copy=True)
        self._units = units
        self._container = np.array(container_A, dtype=np.float64, copy=True)
        self._owns = bool(owns)
        self._instance_closed = False

    @property
    def units(self) -> str:
        return self._units

    @property
    def atom_ids(self) -> np.ndarray:
        return self._ids.copy()

    @property
    def container_A(self) -> np.ndarray:
        """LAMMPS box in Angstrom, including a non-periodic container."""

        return self._container.copy()

    @classmethod
    def from_instance(
        cls,
        instance,
        *,
        atom_ids,
        atomic_numbers,
        units: str,
        fixed=None,
        reference_positions_A=None,
        owns: bool = False,
    ) -> "LammpsOracle":
        """Bind a live ``lammps.lammps`` instance.

        The import of ``lammps`` is left to the caller, who constructed
        ``instance``. ``units`` is ``metal`` or ``real``.
        """

        selected = _lammps_units(units)
        ids = _validate_ids(atom_ids)
        n_atoms = ids.size
        numbers = as_atomic_numbers(atomic_numbers, n_atoms)
        natoms = int(instance.get_natoms())
        if natoms != n_atoms:
            raise GeometryError(
                f"LAMMPS has {natoms} atoms; the id list has {n_atoms}"
            )
        boxlo, boxhi, xy, yz, xz, periodicity, _box_change = instance.extract_box()
        container = cell_from_lammps_box(boxlo, boxhi, xy, yz, xz)
        flags = [bool(periodicity[axis]) for axis in range(3)]
        if any(flags):
            cell = as_cell(container)
            pbc = flags
        else:
            cell = None
            pbc = (False, False, False)
        if reference_positions_A is None:
            reference = _gather(instance, "x", ids)
        else:
            reference = reference_positions_A
        return cls(
            instance,
            atom_ids=ids,
            units=selected,
            container_A=container,
            owns=owns,
            atomic_numbers=numbers,
            reference_positions_A=reference,
            fixed=as_mask(fixed, n_atoms),
            cell_A=cell,
            pbc=pbc,
        )

    def _energy_and_forces(self, positions_A: np.ndarray):
        _scatter(self._instance, "x", self._ids, positions_A)
        try:
            self._instance.command(_EVALUATION_COMMAND)
        except Exception as exc:
            raise EngineEvaluationError(f"LAMMPS run 0 failed: {exc}") from exc
        forces = _gather(self._instance, "f", self._ids)
        energy = self._instance.get_thermo("pe")
        if energy is None:
            raise EngineEvaluationError("LAMMPS get_thermo('pe') returned no value")
        return (
            energy_to_eV(energy, self._units),
            forces_to_eV_per_A(forces, self._units),
        )

    def _release(self) -> None:
        if not self._owns or self._instance_closed:
            return
        self._instance_closed = True
        self._instance.close()


def _lammps_units(units: str) -> str:
    selected = canonical_system(units)
    if selected not in (METAL, REAL):
        raise GeometryError(
            "LAMMPS oracle accepts units metal or units real; "
            f"{units!r} is a different unit system"
        )
    return selected


def _validate_ids(atom_ids) -> np.ndarray:
    ids = np.array(atom_ids, dtype=np.int64, copy=True).reshape(-1)
    if ids.size == 0:
        raise GeometryError("LAMMPS oracle requires at least one atom id")
    if np.any(ids < 1) or np.any(ids > _MAX_TAG):
        raise GeometryError(
            "LAMMPS atom ids are positive and fit in a signed 32-bit integer"
        )
    if np.unique(ids).size != ids.size:
        raise GeometryError("LAMMPS atom ids are unique")
    return ids.astype(np.int32, copy=False)


def _c_ints(ids: np.ndarray):
    buf = (ctypes.c_int * ids.size)()
    for index, value in enumerate(ids.tolist()):
        buf[index] = int(value)
    return buf


def _c_doubles(flat: np.ndarray):
    values = np.ascontiguousarray(flat, dtype=np.float64).reshape(-1)
    buf = (ctypes.c_double * values.size)()
    ctypes.memmove(
        buf,
        values.ctypes.data,
        values.size * ctypes.sizeof(ctypes.c_double),
    )
    return buf


def _copy_doubles(data, n3: int) -> np.ndarray:
    if data is None:
        raise EngineEvaluationError("LAMMPS returned no per-atom data")
    if isinstance(data, np.ndarray):
        flat = np.array(data, dtype=np.float64, copy=True).reshape(-1)
    else:
        viewed = np.ctypeslib.as_array(data)
        flat = np.array(viewed, dtype=np.float64, copy=True).reshape(-1)
    if flat.size != n3:
        raise EngineEvaluationError(
            f"LAMMPS returned {flat.size} doubles; expected {n3}"
        )
    return flat


def _gather(instance, name: str, ids: np.ndarray) -> np.ndarray:
    data = instance.gather_atoms_subset(
        name, _LAMMPS_DOUBLE, _COMPONENTS, int(ids.size), _c_ints(ids)
    )
    return _copy_doubles(data, int(ids.size) * _COMPONENTS).reshape(ids.size, 3)


def _scatter(instance, name: str, ids: np.ndarray, rows: np.ndarray) -> None:
    instance.scatter_atoms_subset(
        name,
        _LAMMPS_DOUBLE,
        _COMPONENTS,
        int(ids.size),
        _c_ints(ids),
        _c_doubles(rows),
    )
