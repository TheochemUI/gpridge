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
        version = data["schema_version"]
        if version not in (1, 2, 3) or data["complete"] is not True:
            raise ValueError("unsupported or incomplete Cartesian oracle stencil")
        # Schema 1 is a central stencil along the Cartesian axes. It carries
        # no refinement evidence, so a soft mode under the antisymmetry
        # tolerance stays unresolved. Schema 2 adds the refinement block.
        # Schema 3 is a central stencil along the stored orthonormal
        # directions, one row each, and may carry the refinement block.
        self.schema_version = int(version)
        self.displacement = float(data["displacement_A"])
        self.wall_s = float(data["wall_s"])
        self.numbers = np.asarray(data["atomic_numbers"])
        self.cell = np.asarray(data["cell_A"], dtype=float).reshape(3, 3)
        self.positions = np.asarray(data["positions_A"], dtype=float)
        self.energies = np.asarray(data["energies_eV"], dtype=float)
        self.gradients = np.asarray(data["gradients_eV_per_A"], dtype=float)
        dimension = 3 * self.numbers.size
        if self.schema_version == 3:
            self.directions = np.asarray(data["directions"], dtype=float)
            if (
                self.directions.ndim != 2
                or self.directions.shape[1] != dimension
                or not 0 < self.directions.shape[0] <= dimension
                or not np.isfinite(self.directions).all()
                or not np.allclose(
                    self.directions @ self.directions.T,
                    np.eye(self.directions.shape[0]),
                    rtol=0,
                    atol=1e-10,
                )
            ):
                raise ValueError("stencil directions are not orthonormal rows")
        else:
            self.directions = np.eye(dimension)
        count = 2 * self.directions.shape[0] + 1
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
        for k, direction in enumerate(self.directions):
            expected[2 * k + 1] += self.displacement * direction
            expected[2 * k + 2] -= self.displacement * direction
        if not np.allclose(self.positions, expected, rtol=0, atol=self._tolerance):
            raise ValueError("measurements do not form a complete Cartesian stencil")
        self.oracle_calls = 0
        self._used = set()
        self.refinement = None
        if self.schema_version in (2, 3) and "refinement" in data:
            block = data["refinement"]
            positions = np.asarray(block["positions_A"], dtype=float)
            gradients = np.asarray(block["gradients_eV_per_A"], dtype=float)
            if (
                positions.ndim != 2
                or gradients.shape != positions.shape
                or positions.shape[1] != dimension
                or positions.shape[0] == 0
                or not np.isfinite(positions).all()
                or not np.isfinite(gradients).all()
                or type(block["first_order"]) is not bool
                or type(block["higher_order"]) is not bool
            ):
                raise ValueError("invalid stored index-refinement probes")
            self.refinement = {
                "positions": positions,
                "gradients": gradients,
                "negative_upper": float(block["negative_upper"]),
                "positive_lower": float(block["positive_lower"]),
                "negative_pair_upper": float(block["negative_pair_upper"]),
                "first_order": block["first_order"],
                "higher_order": block["higher_order"],
            }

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

    def stored_refinement_evaluator(self):
        """Serve the driver's stored probes. None when the file has none.

        A missing block leaves the coarse stencil unresolved. A block that
        does not contain a requested probe is incomplete evidence.
        """
        if self.refinement is None:
            return None
        positions = np.vstack((self.positions, self.refinement["positions"]))
        gradients = np.vstack((self.gradients, self.refinement["gradients"]))
        # The driver's Eigen modes and this reader's LAPACK modes agree to
        # far less than a stencil step. A reused axis sample can also sit in
        # both the central stencil and the refinement block.
        tolerance = max(self._tolerance, 1e-8)

        def evaluate(requested):
            rows = []
            for point in np.asarray(requested, dtype=float):
                flat = np.asarray(point, dtype=float).ravel()
                matches = np.flatnonzero(
                    np.max(np.abs(positions - flat), axis=1) <= tolerance
                )
                if len(matches) == 0:
                    raise ValueError(
                        "stored refinement does not contain the requested probe"
                    )
                chosen = gradients[matches]
                if (
                    len(matches) > 1
                    and np.max(np.abs(chosen - chosen[:1])) > tolerance
                ):
                    raise ValueError(
                        "stored refinement probes disagree at one geometry"
                    )
                rows.append(chosen[0].copy())
            return np.asarray(rows, dtype=float)

        return evaluate

    def close(self):
        """Match the lifecycle of a live oracle without owning a native handle."""
