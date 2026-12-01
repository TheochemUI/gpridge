# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Oracle contract for a saddle or path search.

``evaluate`` returns energy in eV and Cartesian forces in eV/Angstrom.
The gradient is the negative of the force, which is the sign the simple
NEB oracle uses. The force callback writes the force itself and writes
a variance of 0, the value used when the evaluation is the true surface
and has no surrogate variance.

One instance is used by one thread. ``close`` is idempotent. A closed
oracle rejects later evaluations. Fixed atoms are put back on the
reference coordinates before the evaluator runs, and their force
components are then zero. The caller's position array is not modified.

The cell is the cell stored at construction. A caller who passes a
different cell gets ``GeometryError`` from ``evaluate``. ``write_oracle``
and ``write_force`` catch that error and write non-finite output, which
is the C callback's rejected-evaluation signal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from gpridge.integrations.errors import (
    EngineEvaluationError,
    GeometryError,
    IntegrationError,
    LifecycleError,
)
from gpridge.integrations.geometry import (
    as_atomic_numbers,
    as_cell,
    as_mask,
    as_pbc,
    cell_and_pbc_from_atoms,
    cells_match,
    normalize_positions,
    restore_fixed_positions,
    zero_fixed_components,
)

_UNSET = object()


@dataclass(frozen=True)
class Evaluation:
    """One evaluation in GPRidge units."""

    energy_eV: float
    forces_eV_per_A: np.ndarray
    gradient_eV_per_A: np.ndarray


def _floating_buffer(buf, size: int, name: str) -> np.ndarray:
    if not isinstance(buf, np.ndarray):
        raise GeometryError(f"{name} buffer must be a NumPy array")
    if buf.shape != (size,):
        raise GeometryError(f"{name} buffer has shape {buf.shape}; expected ({size},)")
    if not np.issubdtype(buf.dtype, np.floating):
        raise GeometryError(f"{name} buffer must hold floating-point values")
    if not buf.flags.writeable:
        raise GeometryError(f"{name} buffer is not writable")
    return buf


class Oracle:
    """A Cartesian energy and force evaluation with a fixed geometry contract."""

    def __init__(
        self,
        evaluator=None,
        *,
        atomic_numbers,
        reference_positions_A,
        fixed=None,
        cell_A=None,
        pbc=None,
    ):
        self._evaluator = evaluator
        positions = normalize_positions(
            reference_positions_A, _count_atoms(reference_positions_A)
        )
        n_atoms = positions.shape[0]
        self._n_atoms = n_atoms
        self._atomic_numbers = as_atomic_numbers(atomic_numbers, n_atoms)
        self._reference = positions
        self._fixed = as_mask(fixed, n_atoms)
        self._cell = as_cell(cell_A)
        self._pbc = as_pbc(pbc, self._cell)
        self._closed = False
        self.last_failure: str | None = None

    @property
    def n_atoms(self) -> int:
        return self._n_atoms

    @property
    def atomic_numbers(self) -> np.ndarray:
        return self._atomic_numbers.copy()

    @property
    def reference_positions_A(self) -> np.ndarray:
        return self._reference.copy()

    @property
    def fixed(self) -> np.ndarray:
        return self._fixed.copy()

    @property
    def cell_A(self) -> np.ndarray | None:
        if self._cell is None:
            return None
        return self._cell.copy()

    @property
    def pbc(self) -> np.ndarray:
        return self._pbc.copy()

    @property
    def closed(self) -> bool:
        return self._closed

    def evaluate(self, positions, *, cell=_UNSET, atomic_numbers=None) -> Evaluation:
        """Energy, force, and gradient at ``positions``.

        ``cell`` defaults to the stored cell and is not a request to
        drop periodicity. Pass a cell only to assert that it matches.
        """

        self._require_open()
        prepared = normalize_positions(positions, self._n_atoms)
        if atomic_numbers is not None:
            numbers = as_atomic_numbers(atomic_numbers, self._n_atoms)
            if not np.array_equal(numbers, self._atomic_numbers):
                raise GeometryError("atomic numbers do not match the oracle")
        if cell is not _UNSET:
            incoming = as_cell(cell)
            if not cells_match(incoming, self._cell):
                raise GeometryError("cell does not match the oracle cell")
        restore_fixed_positions(prepared, self._reference, self._fixed)
        try:
            energy, forces = self._energy_and_forces(prepared)
        except IntegrationError:
            raise
        except Exception as exc:
            raise EngineEvaluationError(f"evaluation failed: {exc}") from exc
        force_rows = np.array(forces, dtype=np.float64, copy=True)
        if force_rows.shape != (self._n_atoms, 3):
            raise GeometryError(
                f"evaluator returned forces of shape {force_rows.shape}; "
                f"expected ({self._n_atoms}, 3)"
            )
        zero_fixed_components(force_rows, self._fixed)
        gradient = -force_rows
        if np.any(self._fixed):
            gradient[self._fixed] = 0.0
        self.last_failure = None
        return Evaluation(float(energy), force_rows, gradient)

    def as_neb_oracle(self):
        """Return ``positions -> (energy_eV, gradient)`` with a flat gradient.

        Exceptions propagate. The C buffer writers are ``write_oracle``
        and ``write_force``.
        """

        def oracle(positions):
            evaluation = self.evaluate(positions)
            return evaluation.energy_eV, evaluation.gradient_eV_per_A.reshape(-1)

        return oracle

    def as_calculator(self) -> "OracleCalculator":
        """Return a calculator with ``get_potential_energy`` and ``get_forces``."""

        return OracleCalculator(self)

    def write_oracle(self, n_coords: int, positions, energy, gradient) -> None:
        """Fill the simple C oracle buffers.

        ``energy[0]`` is eV. ``gradient`` is ``dE/dR`` in eV/Angstrom,
        length ``n_coords``, in ``x, y, z`` atom order. A rejected
        evaluation writes non-finite values and records ``last_failure``.
        """

        if n_coords % 3 != 0 or n_coords // 3 != self._n_atoms:
            raise GeometryError(
                f"n_coords is {n_coords}; this oracle has {self._n_atoms} atoms"
            )
        energy_buf = _floating_buffer(energy, 1, "energy")
        gradient_buf = _floating_buffer(gradient, n_coords, "gradient")
        try:
            evaluation = self.evaluate(positions)
        except IntegrationError as exc:
            self._reject(exc, energy_buf, gradient_buf)
            return
        energy_buf[0] = evaluation.energy_eV
        gradient_buf[:] = evaluation.gradient_eV_per_A.reshape(-1)

    def write_force(
        self,
        n_atoms: int,
        positions,
        atomic_numbers,
        forces,
        energy,
        variance=None,
        box=None,
    ) -> None:
        """Fill the C force-callback buffers.

        ``forces`` receives ``-dE/dR``. On success ``variance[0]`` is 0
        when ``variance`` is present. ``box``, when present, is nine
        row-major cell components and must match the stored cell. With
        no box buffer, the callback uses the stored cell directly. A
        rejected evaluation writes non-finite energy, forces, and
        variance, and leaves ``box`` unchanged.
        """

        if int(n_atoms) != self._n_atoms:
            raise GeometryError(
                f"n_atoms is {n_atoms}; this oracle has {self._n_atoms} atoms"
            )
        energy_buf = _floating_buffer(energy, 1, "energy")
        force_buf = _floating_buffer(forces, 3 * self._n_atoms, "forces")
        variance_buf = (
            None if variance is None else _floating_buffer(variance, 1, "variance")
        )
        box_buf = None if box is None else _box_buffer(box)
        cell_argument = _UNSET if box_buf is None else box_buf.reshape(3, 3)
        try:
            evaluation = self.evaluate(
                positions,
                cell=cell_argument,
                atomic_numbers=atomic_numbers,
            )
        except IntegrationError as exc:
            self._reject(exc, energy_buf, force_buf, variance_buf)
            return
        energy_buf[0] = evaluation.energy_eV
        force_buf[:] = evaluation.forces_eV_per_A.reshape(-1)
        if variance_buf is not None:
            variance_buf[0] = 0.0
        if box_buf is not None:
            box_buf[:] = self._cell.reshape(9)

    def close(self) -> None:
        """Release owned engine state. A second call does nothing."""

        if self._closed:
            return
        self._closed = True
        self._release()

    def _release(self) -> None:
        return None

    def __enter__(self):
        self._require_open()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
        return False

    def _energy_and_forces(self, positions_A: np.ndarray):
        if self._evaluator is None:
            raise EngineEvaluationError("oracle has no evaluator")
        return self._evaluator(positions_A, self._cell)

    def _require_open(self) -> None:
        if self._closed:
            raise LifecycleError("oracle is closed")

    def _reject(self, exc: IntegrationError, *buffers: np.ndarray | None) -> None:
        self.last_failure = str(exc)
        for buf in buffers:
            if buf is not None:
                buf[:] = math.nan


class OracleCalculator:
    """Duck-typed calculator over one :class:`Oracle`.

    ``get_potential_energy`` and ``get_forces`` share one evaluation for
    a given positions, atomic-number, and cell key. The next distinct
    geometry evaluates again. ``force_consistent`` selects the same
    energy: this calculator has one energy per geometry.
    """

    implemented_properties = ("energy", "forces")
    name = "gpridge-oracle"

    def __init__(self, oracle: Oracle):
        self._oracle = oracle
        self._key = None
        self._cached: Evaluation | None = None
        self.results: dict = {}

    def calculate(self, atoms=None, properties=None, system_changes=None):
        self._oracle._require_open()
        if atoms is None:
            raise GeometryError("calculate requires atoms")
        positions = np.asarray(atoms.get_positions(), dtype=np.float64)
        numbers = np.asarray(atoms.get_atomic_numbers())
        cell, _pbc = cell_and_pbc_from_atoms(atoms)
        if not np.array_equal(_pbc, self._oracle.pbc):
            raise GeometryError("periodic boundary conditions do not match the oracle")
        key = (
            positions.tobytes(),
            np.ascontiguousarray(numbers).tobytes(),
            None if cell is None else cell.tobytes(),
        )
        if key != self._key or self._cached is None:
            self._cached = self._oracle.evaluate(
                positions, cell=cell, atomic_numbers=numbers
            )
            self._key = key
        self.results = {
            "energy": self._cached.energy_eV,
            "forces": self._cached.forces_eV_per_A.copy(),
        }
        return self.results

    def get_potential_energy(self, atoms=None, force_consistent=False):
        self.calculate(atoms, ("energy",))
        return self.results["energy"]

    def get_forces(self, atoms=None):
        self.calculate(atoms, ("forces",))
        return self.results["forces"].copy()


def _count_atoms(reference_positions) -> int:
    array = np.asarray(reference_positions)
    if array.ndim == 2 and array.shape[1] == 3:
        return int(array.shape[0])
    if array.ndim == 1 and array.shape[0] % 3 == 0:
        return int(array.shape[0] // 3)
    raise GeometryError(
        f"reference positions have shape {array.shape}; expected (N, 3) or (3N,)"
    )


def _box_buffer(box) -> np.ndarray:
    if not isinstance(box, np.ndarray):
        raise GeometryError("box buffer must be a NumPy array")
    if box.shape == (3, 3):
        if not box.flags.c_contiguous:
            raise GeometryError("box buffer must be C-contiguous row-major")
        flat = box.reshape(9)
    elif box.shape == (9,):
        flat = box
    else:
        raise GeometryError(
            f"box buffer has shape {box.shape}; expected (9,) or (3, 3)"
        )
    if not np.issubdtype(flat.dtype, np.floating) or not flat.flags.writeable:
        raise GeometryError("box buffer must be a writable floating-point array")
    return flat
