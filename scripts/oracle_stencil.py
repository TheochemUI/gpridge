# SPDX-License-Identifier: MIT
"""ASE access to a complete set of measured Cartesian oracle displacements."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from ase.calculators.calculator import Calculator, all_changes


class OracleStencilCalculator(Calculator):
    """Return retained measurements only; reject every unmeasured geometry."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, path: str | Path):
        super().__init__()
        self.path = Path(path).resolve(strict=True)
        data = json.loads(self.path.read_text())
        if data["schema_version"] != 1 or data["complete"] is not True:
            raise ValueError("unsupported or incomplete Cartesian oracle stencil")
        self.displacement = float(data["displacement_A"])
        self.wall_s = float(data["wall_s"])
        self.numbers = np.asarray(data["atomic_numbers"])
        self.cell = np.asarray(data["cell_A"], dtype=float).reshape(3, 3)
        self.positions = np.asarray(data["positions_A"], dtype=float)
        self.energies = np.asarray(data["energies_eV"], dtype=float)
        self.gradients = np.asarray(data["gradients_eV_per_A"], dtype=float)
        dimension = 3 * self.numbers.size
        count = 2 * dimension + 1
        self.measurement_count = count
        self.center_reused = data.get("center_reused", False)
        self.recorded_oracle_calls = data["oracle_calls"]
        if (
            self.numbers.ndim != 1
            or dimension == 0
            or not np.issubdtype(self.numbers.dtype, np.integer)
            or np.any(self.numbers <= 0)
            or self.positions.shape != (count, dimension)
            or self.energies.shape != (count,)
            or self.gradients.shape != (count, dimension)
            or type(self.center_reused) is not bool
            or type(self.recorded_oracle_calls) is not int
            or self.recorded_oracle_calls != count - int(self.center_reused)
            or not np.isfinite(self.displacement)
            or self.displacement <= 0
            or not np.isfinite(self.wall_s)
            or self.wall_s < 0
            or not all(
                np.isfinite(array).all()
                for array in (self.cell, self.positions, self.energies, self.gradients)
            )
        ):
            raise ValueError("invalid Cartesian oracle measurements or call count")
        self._tolerance = (
            64 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(self.positions))))
        )
        if self.displacement <= 4 * self._tolerance:
            raise ValueError("Cartesian stencil displacement is not resolvable")
        expected = np.repeat(self.positions[:1], count, axis=0)
        for coordinate in range(dimension):
            expected[2 * coordinate + 1, coordinate] += self.displacement
            expected[2 * coordinate + 2, coordinate] -= self.displacement
        if not np.allclose(self.positions, expected, rtol=0, atol=self._tolerance):
            raise ValueError("measurements do not form a complete Cartesian stencil")
        self.oracle_calls = 0
        self._used = set()

    @property
    def measurements_used(self):
        return len(self._used)

    def _check_system(self, atoms):
        if not np.array_equal(atoms.numbers, self.numbers):
            raise ValueError("atomic species differ from the measured stencil")
        if not np.allclose(atoms.cell.array, self.cell, rtol=0, atol=self._tolerance):
            raise ValueError("simulation cell differs from the measured stencil")

    def attach(self, atoms):
        """Bind the measured center to a geometry preserving its Cartesian values."""
        self._check_system(atoms)
        if not np.allclose(
            atoms.positions.ravel(), self.positions[0], rtol=0, atol=self._tolerance
        ):
            raise ValueError("saddle geometry differs from the measured center")
        atoms.set_positions(self.positions[0].reshape(-1, 3))
        atoms.calc = self

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        self._check_system(self.atoms)
        matches = np.flatnonzero(
            np.max(np.abs(self.positions - self.atoms.positions.ravel()), axis=1)
            <= self._tolerance
        )
        if len(matches) != 1:
            raise ValueError("requested geometry has no unique oracle measurement")
        index = int(matches[0])
        self.results = {
            "energy": float(self.energies[index]),
            "forces": -self.gradients[index].reshape(-1, 3).copy(),
        }
        self._used.add(index)

    def close(self):
        """Match the lifecycle of a live oracle without owning a native handle."""
