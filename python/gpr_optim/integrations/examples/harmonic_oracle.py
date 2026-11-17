# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Two-atom spring in the oracle layout.

Atom 0 is fixed at the origin. Atom 1 starts at 1.25 Angstrom on x.
The spring constant is 2 eV/Angstrom^2 and the rest length is 1 Angstrom.
The energy at that geometry is 0.0625 eV. The gradient on atom 1 is
0.5 eV/Angstrom along x. The gradient on atom 0 is 0 because that atom
is fixed, after the evaluator has computed the pair force.

Run this module with ``gpr_optim`` on ``PYTHONPATH``. The process
status is 0 when the three printed values match those figures. Energy
is in eV and the gradient is in eV/Angstrom.
"""

from __future__ import annotations

import numpy as np

from gpr_optim.integrations import Oracle

K_EV_PER_A2 = 2.0
R0_A = 1.0
REFERENCE_A = np.array([[0.0, 0.0, 0.0], [1.25, 0.0, 0.0]], dtype=np.float64)


def spring_energy_forces(positions_A, cell_A):
    """Pair energy in eV and forces in eV/Angstrom. ``cell_A`` is unused."""

    delta = positions_A[1] - positions_A[0]
    distance = float(np.linalg.norm(delta))
    if distance == 0.0:
        raise ValueError("the two atoms coincide")
    extension = distance - R0_A
    unit = delta / distance
    energy = 0.5 * K_EV_PER_A2 * extension * extension
    magnitude = K_EV_PER_A2 * extension
    forces = np.zeros((2, 3), dtype=np.float64)
    forces[0] = magnitude * unit
    forces[1] = -magnitude * unit
    return energy, forces


def build_oracle() -> Oracle:
    """Oracle for the reference geometry, with atom 0 fixed."""

    return Oracle(
        spring_energy_forces,
        atomic_numbers=(1, 1),
        reference_positions_A=REFERENCE_A,
        fixed=(0,),
    )


def main() -> int:
    """Evaluate the oracle at its reference geometry and print the result.

    Returns 0 when the energy and gradient equal the known values for the
    spring (0.0625 eV and 0.5 eV/Angstrom on atom 1 along x), 1 otherwise.
    """
    with build_oracle() as oracle:
        evaluation = oracle.evaluate(oracle.reference_positions_A)
    gradient = evaluation.gradient_eV_per_A
    print(f"energy_eV={evaluation.energy_eV:.4f}")
    print(
        "gradient_atom0_eV_per_Angstrom="
        f"{gradient[0, 0]:.1f} {gradient[0, 1]:.1f} {gradient[0, 2]:.1f}"
    )
    print(
        "gradient_atom1_eV_per_Angstrom="
        f"{gradient[1, 0]:.1f} {gradient[1, 1]:.1f} {gradient[1, 2]:.1f}"
    )
    matches = (
        evaluation.energy_eV == 0.0625
        and gradient[0, 0] == 0.0
        and gradient[0, 1] == 0.0
        and gradient[0, 2] == 0.0
        and gradient[1, 0] == 0.5
        and gradient[1, 1] == 0.0
        and gradient[1, 2] == 0.0
    )
    return 0 if matches else 1


if __name__ == "__main__":
    raise SystemExit(main())
