# SPDX-License-Identifier: MIT
# Copyright (c) gpridge developers
# See LICENSE for details.

"""Oracle-call pins for the LJ pentamer GP dimer.

The start geometry is the TestDimer mixture, 0.6 reactant + 0.4 product of
``examples/lj-pentamer``, with ASE Lennard-Jones (epsilon = 1, sigma = 1,
rc = 30). ``GPDimer.run(fmax=0.05, steps=200)`` and seed 42.

The three passing (norm, profile) pairs stop on the certified saddle with
three calls of slack. ``gprd_zbl`` evaluates the published Student-t prior
(nu = 20, s2 = 1) that the dimer defaults install.

Under Python wheel builds (``-Duse_openmp=true`` in ``pyproject.toml``),
``forward_solve`` / ``back_solve`` route through
``portable_tiles::solveLeftGeneral`` (dynamic-column triangular solve) rather
than Eigen's fixed-column ``triangularView::solve(VectorXd)`` used by the
default non-OpenMP C++ Meson build. Both solve to machine precision (~1e-15),
but the ~1e-14 rounding difference on call 3 steers the
``("max_force_on_atom", "extended")`` trajectory onto an index-2 saddle
(E = -6.2108 eV); min-mode escape then leaves the force tolerance and stops
with ``uncertified_force_stop`` after 268 calls (pre-existing on ``develop``).
"""

from pathlib import Path

import numpy as np
import pytest

ase = pytest.importorskip("ase")

from ase import Atoms  # noqa: E402
from ase.calculators.lj import LennardJones  # noqa: E402

from gpr_optim.dimer import GPDimer  # noqa: E402
from gpr_optim.gp import GaussianProcess  # noqa: E402

_ROOT = Path(__file__).resolve().parents[2]
_FMAX = 0.05
_SADDLE_ENERGY = -8.480628


def _component_positions(path):
    lines = path.read_text().splitlines()
    start = lines.index("Coordinates of Component 1") + 1
    rows = []
    for line in lines[start:]:
        if not line.strip():
            break
        rows.append([float(word) for word in line.split()[:3]])
    return np.asarray(rows, dtype=np.float64)


def _pentamer():
    reactant = _component_positions(_ROOT / "examples/lj-pentamer/reactant.con")
    product = _component_positions(_ROOT / "examples/lj-pentamer/product.con")
    atoms = Atoms(
        "Ne5",
        positions=0.6 * reactant + 0.4 * product,
        cell=[30.0, 30.0, 30.0],
        pbc=False,
    )
    return atoms


def _lj():
    return LennardJones(epsilon=1.0, sigma=1.0, rc=30.0, smooth=False)


@pytest.mark.parametrize(
    ("norm", "profile", "lower"),
    [
        ("l2", "extended", 50),
        ("l2", "gprd_zbl", 67),
        pytest.param(
            "max_force_on_atom",
            "extended",
            114,
            marks=pytest.mark.xfail(
                strict=True,
                reason=(
                    "Under -Duse_openmp=true (pyproject.toml wheel default), "
                    "portable_tiles::solveLeftGeneral uses dynamic-column "
                    "triangular solve (~1e-14 rounding diff vs Eigen vector "
                    "solve on call 3), steering max_force_on_atom+extended "
                    "into an index-2 saddle and uncertified_force_stop after "
                    "268 oracle calls (pre-existing on develop)."
                ),
            ),
        ),
        ("max_force_on_atom", "gprd_zbl", 56),
    ],
)
def test_pentamer_dimer_oracle_calls(norm, profile, lower):
    atoms = _pentamer()
    calc = _lj()
    dimer = GPDimer(
        atoms,
        oracle=calc,
        gp=GaussianProcess(),
        seed=42,
        verbose=False,
        model_profile=profile,
        convergence_force_norm=norm,
    )
    dimer.run(fmax=_FMAX, steps=200)

    final = dimer.atoms.copy()
    final.calc = _lj()
    energy = float(final.get_potential_energy())
    forces = final.get_forces()
    per_atom = np.linalg.norm(forces, axis=1)
    if norm == "l2":
        force = float(np.linalg.norm(forces))
    else:
        force = float(per_atom.max())

    assert dimer.converged
    assert dimer.certified
    assert dimer.termination_reason == "force_converged"
    assert lower <= dimer.oracle_calls <= lower + 3
    assert energy == pytest.approx(_SADDLE_ENERGY, abs=1.0e-3)
    assert force < _FMAX
