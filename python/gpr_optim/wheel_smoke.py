# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Import check and a short Muller-Brown GP-dimer run.

``python -m gpr_optim.wheel_smoke`` is the install test for an sdist or a
wheel. It uses the atomic dimer directly, so the base install is enough;
ASE is not required. Two atoms move. The second atom's ``x, y`` lie on
the Muller-Brown surface, a spring holds the pair apart along ``z``, and
another spring holds the first atom near the origin.
"""

from __future__ import annotations

import math

import numpy as np

from gpr_optim._api import preset_parameters
from gpr_optim._core import (
    AtomicDimer,
    AtomsConfiguration,
    Observation,
    PotentialWrapper,
    initialize_atoms_config,
)


def muller_brown(xy: np.ndarray) -> tuple[float, np.ndarray]:
    """Energy and Cartesian gradient of the standard Muller-Brown surface."""
    a = np.array([-200.0, -100.0, -170.0, 15.0])
    b = np.array([-1.0, -1.0, -6.5, 0.7])
    c = np.array([0.0, 0.0, 11.0, 0.6])
    d = np.array([-10.0, -10.0, -6.5, 0.7])
    x0 = np.array([1.0, 0.0, -0.5, -1.0])
    y0 = np.array([0.0, 0.5, 1.5, 1.0])
    dx, dy = xy[0] - x0, xy[1] - y0
    terms = a * np.exp(b * dx**2 + c * dx * dy + d * dy**2)
    gradient = np.array(
        [
            float(np.sum(terms * (2 * b * dx + c * dy))),
            float(np.sum(terms * (c * dx + 2 * d * dy))),
        ]
    )
    return float(np.sum(terms)), gradient


def _configuration(positions: np.ndarray) -> AtomsConfiguration:
    n = positions.shape[0]
    cfg = AtomsConfiguration()
    cfg.positions = np.ascontiguousarray(positions, dtype=np.float64).reshape(1, -1)
    cfg.atomic_nrs = np.ones((1, n), dtype=np.int32)
    cfg.atomic_masses = np.ones(n, dtype=np.float64)
    cfg.id = np.arange(n, dtype=np.uint32).reshape(1, -1)
    # Both atoms move. A frozen atom leaves the moving-atom pair index
    # outside the moving-atom geometry the gradient kernel checks.
    cfg.is_frozen = np.zeros((1, n), dtype=np.uint8)
    initialize_atoms_config(
        cfg,
        np.zeros(n, dtype=np.uint32),
        cfg.positions.copy(),
        -1.0,
        1,
    )
    return cfg


def run() -> tuple[int, float, str]:
    """Run a few dimer steps. Returns oracle calls, energy and stop reason."""
    # Atom 1 starts next to the Muller-Brown saddle near (0.212, 0.293).
    # Atom 0 is held near the origin by a spring so the pair stays apart.
    positions = np.array(
        [[0.0, 0.0, 0.0], [0.212486, 0.293, 2.0]],
        dtype=np.float64,
    )
    spring = 25.0
    anchor = 50.0

    def potential(pos, _atomic_numbers, forces, _box) -> float:
        xy = np.asarray(pos[1, :2], dtype=np.float64)
        energy, gradient = muller_brown(xy)
        bond = float(pos[1, 2] - pos[0, 2] - 2.0)
        energy += 0.5 * spring * bond * bond
        energy += 0.5 * anchor * float(np.dot(pos[0], pos[0]))
        forces[:] = 0.0
        forces[0] = -anchor * np.asarray(pos[0], dtype=np.float64)
        forces[0, 2] += spring * bond
        forces[1, 0] = -gradient[0]
        forces[1, 1] = -gradient[1]
        forces[1, 2] = -spring * bond
        return float(energy)

    ncoords = positions.size
    empty = Observation()
    empty.R = np.zeros((0, ncoords))
    empty.E = np.zeros((0, 1))
    empty.G = np.zeros((0, ncoords))
    middle = Observation()
    middle.R = positions.reshape(1, -1).copy()
    middle.E = np.zeros((0, 1))
    middle.G = np.zeros((0, ncoords))
    orient = np.array([[1.0, 0.0, 0.0, -1.0, 0.0, 0.0]], dtype=np.float64)
    orient /= np.linalg.norm(orient)

    params = preset_parameters("fast")
    params["num_bigiter"] = 1
    params["num_iter"] = 15
    params["report_level"] = 0

    dimer = AtomicDimer()
    dimer.initialize(
        params, empty, middle, orient, _configuration(positions)
    )
    dimer.set_max_oracle_calls(16)
    dimer.execute(PotentialWrapper(potential))
    calls = int(dimer.get_total_force_calls())
    # get_final_energy is relative to the zero level taken from the first
    # evaluation, so a run that stops at its start reports 0. The absolute
    # energy is the Muller-Brown value.
    relative = float(dimer.get_final_energy())
    zero = float(dimer.get_energy_zero_level())
    energy = relative + zero
    reason = str(dimer.get_termination_reason())
    if calls <= 0:
        raise RuntimeError(f"Muller-Brown GP-dimer made no oracle calls ({reason})")
    if not math.isfinite(energy) or abs(energy) < 1.0:
        raise RuntimeError(
            f"Muller-Brown GP-dimer energy {energy} is not a surface value ({reason})"
        )
    return calls, energy, reason


def main() -> None:
    """Run the Mueller-Brown GP-dimer smoke test and print one summary line."""
    import gpr_optim

    calls, energy, reason = run()
    print(
        f"gpr_optim {gpr_optim.__version__}: "
        f"Muller-Brown GP-dimer calls={calls} energy={energy:.6g} stop={reason}"
    )


if __name__ == "__main__":
    main()
